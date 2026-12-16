"""H542. Frozen-menu multi-payment feasibility on the H507 histories.

Cost is the recorded fraction of the treasury, gain and gap are influence
points. The engine may recompute offers after each gift. Neither later
legality nor actual alliances and delegate counts can be inferred here.
"""
import argparse
from collections import defaultdict
from itertools import combinations_with_replacement
import json
from pathlib import Path
from statistics import mean

import numpy as np

from arb1324_transfer import subset
from arb1332_options import DATA as PANEL_DATA, PANEL, score as check_panel
from arb1334_gifts import DATA as GIFT_DATA, gift_options

DATA = Path(__file__).with_suffix(".jsonl")


def extract(panel):
    earlier = {(r["wave"], r["episode"]): r["gifts"]
               for r in map(json.loads, GIFT_DATA.read_text().splitlines())}
    for wave, iteration, _, _ in PANEL:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        meta = json.loads((root / "manifest.json").read_text())
        rec = json.loads((root / "iterations.jsonl").read_text().splitlines()[-1])
        assert rec["iteration"] == iteration and rec["telemetry"]["cp_leak"] == 0
        assert meta["engine_env"]["CIV5_FC_V18_CS_GIFT_UNCAP"] == "1"
        group = [r for r in panel if r["wave"] == wave]
        with np.load(root / f"iter_{iteration:04d}/batch.npz") as z:
            ep, seed, sub, act, turn = (z[k] for k in (
                "episode_id", "source_seed", "sub_id", "chosen_idx", "turn"))
            idx = np.flatnonzero((sub == 12) & np.isin(seed, [r["seed"] for r in group]))
            mask, verb, feat = (subset(z, k, idx) for k in ("cand_mask", "cand_verb", "cand_feat"))
            selected = np.arange(len(idx)), act[idx]
            assert (act[idx] >= 0).all() and mask[selected].all() and np.isfinite(feat).all()
            f = feat.astype(np.float32)
            gift, cross = gift_options(mask, verb, f)
            for r in group:
                take = ep[idx] == r["episode"]
                assert (seed[idx[take]] == r["seed"]).all() and meta["engine_sha256"] == r["engine"]
                keep = take & gift.any(axis=1)
                events = np.column_stack((turn[idx][keep], cross[keep].any(axis=1),
                                          cross[selected][keep], gift[selected][keep]))
                assert events.astype(int).tolist() == earlier[wave, r["episode"]]
                menus = []
                for i in np.flatnonzero(keep & ~cross.any(axis=1)):
                    t = int(turn[idx[i]])
                    if not any(1 <= v-t <= 20 for v, _ in r["vote"]):
                        continue
                    offers = f[i, gift[i]]
                    if offers[0, 9]:
                        continue
                    assert np.all(offers[:, 9] == 0) and np.all(offers[:, 7] == offers[0, 7])
                    options = [[float(a[1]), round(float(a[4])*60)] for a in offers]
                    menus.append([t, int(gift[selected][i]), round(float(offers[0, 7])*60), options])
                yield dict(wave=wave, episode=r["episode"], menus=menus)


def required(gap, options, budget=1.0):
    for n in range(2, 7):
        for bundle in combinations_with_replacement(options, n):
            if sum(g for _, g in bundle) >= gap and sum(c for c, _ in bundle) <= budget:
                return n
    return None


def score(panel, data):
    check_panel(panel)
    groups = defaultdict(list)
    for r, row in zip(panel, data, strict=True):
        assert (row["wave"], row["episode"]) == (r["wave"], r["episode"])
        counts = dict(menus=0, selected=0, reachable=0, missed=0, unclipped=0, strict=0, loose=0)
        for t, paid, gap, options in row["menus"]:
            assert any(1 <= v-t <= 20 for v, _ in r["vote"]) and paid in (0, 1)
            assert 0 < gap <= 180 and 1 <= len(options) <= 3
            assert all(0 < c <= 1 and 0 < g <= 120 for c, g in options)
            counts["menus"] += 1
            counts["selected"] += paid
            feasible = required(gap, options)
            counts["reachable"] += int(bool(feasible))
            if not paid:
                # Sensitivity to clipping at 180/120 and FP16 cost rounding.
                clear = gap < 180 and all(g < 120 for _, g in options)
                counts["missed"] += int(bool(feasible))
                counts["unclipped"] += int(clear and bool(feasible))
                counts["strict"] += int(clear and bool(required(gap, options, .999)))
                optimistic = [(c, 180 if g == 120 else g) for c, g in options]
                counts["loose"] += int(bool(required(gap, optimistic, 1.001)))
        groups[r["difficulty"], r["seed"]].append(counts)

    def summary(level):
        sets = [g for (d, _), g in groups.items() if d == level or level is None]
        flat = [r for g in sets for r in g]
        result = dict(openings=len(sets), episodes=len(flat))
        for k in flat[0]:
            result[k] = dict(menus=sum(r[k] for r in flat), episodes=sum(bool(r[k]) for r in flat),
                             share=mean(mean(bool(r[k]) for r in g) for g in sets))
        return result

    stats = {name: summary(d) for name, d in (("all", None), ("emperor", 2), ("immortal", 3), ("deity", 4))}
    stats["passed"] = stats["all"]["missed"]["share"] >= .15
    return stats


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    panel = list(map(json.loads, PANEL_DATA.read_text().splitlines()))
    if args.extract:
        records = list(extract(panel))
        score(panel, records)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(score(panel, list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
