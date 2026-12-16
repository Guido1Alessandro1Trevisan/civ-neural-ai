"""H507. Compare two last-action interventions with logged v18 choices.

Run from the repo root with --extract on the controller, or use the compact
companion data. Counts apply only to retained menus in historical batches.
The treatment replaces the first missed action. No later state is simulated.
"""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from arb1324_transfer import subset

DATA = Path(__file__).with_suffix(".jsonl")
# (wave, last retained update, number of openings to score, replicas)
PANEL = [(1275, 6, 13, 4), (1299, 1, 6, 8), (1301, 2, 10, 8), (1303, 1, 7, 8)]


def targets(sub, mask, verb, f):
    # CvLeague resolution 0, full enactment, player 0 (self), not host.
    vote = ((sub[:, None] == 13) & mask & (verb == 55) & (f[:, :, 6] == 1)
            & (f[:, :, 8] == 1/32) & (f[:, :, 9] == 1/32)
            & (f[:, :, 10] == 1) & (f[:, :, 0] == 2.5))
    # GP_BLAST_TOURISM is a separate ability from GP_GREAT_WORK.
    tour = ((sub[:, None] == 14) & mask & (verb == 59)
            & (f[:, :, 9] == 1) & (np.abs(f[:, :, 0].astype(float) - 8.2) < .01))
    return vote, tour


def extract(db):
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        ids = dict(conn.execute("SELECT Type, ID FROM Resolutions"))
    assert ids["RESOLUTION_DIPLOMATIC_VICTORY"] == 0 and ids["RESOLUTION_CHANGE_LEAGUE_HOST"] == 1
    for wave, iteration, count, reps in PANEL:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        m = json.loads((root / "manifest.json").read_text())
        env = m["engine_env"]
        assert env["CIV5_FC_V18_CULTURE_OBS"] == env["CIV5_FC_V18_CS_GIFT_UNCAP"] == "1"
        rec = json.loads((root / "iterations.jsonl").read_text().splitlines()[-1])
        assert rec["iteration"] == iteration and rec["telemetry"]["cp_leak"] == 0
        with np.load(root / f"iter_{iteration:04}/batch.npz") as z:
            ep, seed, diff, turn, done, sub, act, y = (z[k] for k in (
                "episode_id", "source_seed", "diff_id", "turn", "done", "sub_id",
                "chosen_idx", "official_outcome"))
            assert len(ep) == rec["telemetry"]["decisions"]
            starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
            assert len(starts) == len(np.unique(ep))
            seeds = np.unique(seed[diff >= 2])[:count]
            idx = np.flatnonzero(np.isin(seed, seeds) & np.isin(sub, [13, 14]))
            mask, verb, feat = (subset(z, k, idx) for k in ("cand_mask", "cand_verb", "cand_feat"))
            selected = np.arange(len(idx)), act[idx]
            assert (act[idx] >= 0).all() and mask[selected].all() and np.isfinite(feat).all()
            vote, tour = targets(sub[idx], mask, verb, feat)
            for s in seeds:
                episodes = np.unique(ep[seed == s])
                assert len(episodes) == reps
                for eid in episodes:
                    rows = np.flatnonzero(ep == eid)
                    last = rows[-1]
                    assert np.all(seed[rows] == s) and np.all(diff[rows] == diff[last])
                    assert turn[rows[0]] == 0 and done[last] and np.all(y[rows] == y[last])
                    assert np.all(np.diff(turn[rows].astype(int)) >= 0)
                    take = ep[idx] == eid
                    record = dict(wave=wave, engine=m["engine_sha256"], seed=int(s), episode=int(eid),
                                  difficulty=int(diff[last]), win=int(y[last] > 0), end=int(turn[last]))
                    for name, options in (("vote", vote), ("tour", tour)):
                        found = take & options.any(axis=1)
                        record[name] = [[int(turn[idx[i]]), int(options[selected][i])]
                                        for i in np.flatnonzero(found)]
                    yield record


def score(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["seed"], []).append(row)
    assert len(groups) == 36
    for wave, _, count, reps in PANEL:
        subset_groups = [g for g in groups.values() if g[0]["wave"] == wave]
        assert len(subset_groups) == count
        for g in subset_groups:
            assert len(g) == len(set(r["episode"] for r in g)) == reps
            assert all(r["wave"] == wave and r["difficulty"] == g[0]["difficulty"] for r in g)

    def summarize(panel):
        rr = [r for g in panel for r in g]
        out = dict(seeds=len(panel), episodes=len(rr), wins=sum(r["win"] for r in rr))
        for key in ("vote", "tour", "either"):
            def events(r):
                return r["vote"] + r["tour"] if key == "either" else r[key]

            def missed(r):
                return any(not picked for _, picked in events(r))

            out[key] = dict(menus=sum(len(events(r)) for r in rr),
                            offered=sum(bool(events(r)) for r in rr),
                            taken=sum(any(p for _, p in events(r)) for r in rr),
                            missed=sum(map(missed, rr)),
                            share=float(np.mean([sum(map(missed, g))/len(g) for g in panel])))
        return out

    result = {"all": summarize(list(groups.values()))}
    for d, name in [(2, "emperor"), (3, "immortal"), (4, "deity")]:
        result[name] = summarize([g for g in groups.values() if g[0]["difficulty"] == d])
    result["passed"] = result["all"]["either"]["share"] >= .15
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--db", type=Path, default=Path.home() / "civ5-work/data/equal.db")
    args = parser.parse_args()
    if args.extract:
        rows = list(extract(args.db))
        score(rows)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(score(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
