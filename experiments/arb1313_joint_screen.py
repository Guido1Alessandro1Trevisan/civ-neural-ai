"""Retrospective sensitivity analysis on the 36 arb1292 development starts.

Run with --extract on the controller, or without flags for the compact data.
One sign per opening preserves co-movement across the five alternatives.
Symmetry is an assumption, not a measurement of replay noise. Neither this
diagnostic nor the hindsight switch is a deployable policy.
"""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

DATA = Path(__file__).with_suffix(".jsonl")
ARMS = ("defender", "civilian", "route", "walls", "hill")
SEEDS = list(range(1392001, 1392037))


def read(path):
    return json.loads(path.read_text())


def indexed(rows):
    index = {r["seed"]: r for r in rows}
    assert len(rows) == len(index) and sorted(index) == SEEDS
    return index


def extract(root):
    prod, route, walls, hill = [
        indexed(read(root / path)["rows"]) for path in (
            "arb1295/result.json", "arb1302/t100.json", "arb1309/result.json", "arb1311/result.json")]
    panels = []
    for arm in ("control", "wide"):
        folder = root / f"arb1292/screen_arb1292_{arm}_deity"
        cert = read(root / f"arb1292/cert/{arm}/cand_cert.json")
        receipt = read(folder / "eval_receipt.json")
        assert cert["passed"] and receipt["ok"] and receipt["cp_leak"] == receipt["failed_games"] == 0
        assert all(cert[k] == receipt[k] for k in ("checkpoint_sha256", "engine_sha256"))
        rows = indexed(list(map(json.loads, (folder / "eval_games.jsonl").read_text().splitlines())))
        for row in rows.values():
            assert row["difficulty"] == "deity" and row["engine_hash"] == cert["engine_sha256"]
            assert row["rc"] == row["unhandled"] == row["cp_leak"] == row["seat"] == 0
            assert row["summary_valid"] and not row["missing_audit"]
            assert all(cert["env"][k] == v for k, v in row["engine_env"].items())
        panels.append(rows)
    for seed in SEEDS:
        a, b = (panel[seed] for panel in panels)
        for key in ("map", "engine_hash", "engine_env", "major_civs", "major_leaders", "db_hash", "lua_hash"):
            assert a[key] == b[key]
        lost = [int(x["cap_lost"] and x["cap_loss_turn"] <= 100) for x in (a, b)]
        p, r = prod[seed], route[seed]
        cities = a["snapshots"]["t50"]["cities"]
        assert p["base"]["lost"] == r["control"] == lost[0] and p["base"]["cities"] == cities
        effects = [[lost[0] - p[k]["lost"], p[k]["cities"] - cities] for k in ARMS[:2]]
        effects.append([lost[0] - r["route"], r["city_delta"]])
        for alt in (walls[seed], hill[seed]):
            assert p["map"] == alt["map"] == a["map"]
            assert alt["loss100"][0] == lost[0] and alt["cities50"][0] == cities
            effects.append([lost[0] - alt["loss100"][1], alt["cities50"][1] - cities])
        yield dict(seed=seed, map=a["map"], effects=effects, lost100=lost,
                   lost=[int(x["cap_lost"]) for x in (a, b)], wins=[int(x["official_win"]) for x in (a, b)])


def analyze(rows):
    indexed(rows)
    assert sorted(Counter(r["map"] for r in rows).values()) == [12] * 3
    effects = [[v for v, _ in r["effects"]] for r in rows]
    assert all(len(x) == len(ARMS) and set(x) <= {-1, 0, 1} for x in effects)
    # Exact convolution. Zero rows double every count and cancel from the probability.
    dist = Counter({(0,) * len(ARMS): 1})
    for effect in effects:
        if any(effect):
            new = Counter()
            for state, count in dist.items():
                for sign in (-1, 1):
                    new[tuple(a + sign * b for a, b in zip(state, effect))] += count
            dist = new
    n = sum(dist.values())
    details = {}
    for j, (arm, col) in enumerate(zip(ARMS, zip(*effects))):
        m = sum(map(abs, col))
        tail = sum(comb(m, i) for i in range(m + 1) if 2 * i - m >= 4) / 2**m
        assert tail == sum(c for x, c in dist.items() if x[j] >= 4) / n
        details[arm] = dict(saved=col.count(1), reversed=col.count(-1), tail=tail,
                            cities=sum(r["effects"][j][1] for r in rows))
    joint = sum(c for x, c in dist.items() if max(x) >= 4) / n
    switches = [r for r in rows if r["lost100"] == [1, 0]]
    saves = sum(a - b for a, b in (r["lost"] for r in switches))
    wins = sum(b - a for a, b in (r["wins"] for r in switches))
    return dict(arms=details, signs=n, joint=joint, screen_pass=joint < .05,
                switches=len(switches), terminal_saves=saves, net_wins=wins,
                transfer_pass=saves >= 4 and wins >= 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        DATA.write_text("".join(json.dumps(r) + "\n" for r in extract(Path("runs"))))
    print(json.dumps(analyze(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
