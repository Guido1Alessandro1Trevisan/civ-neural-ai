"""H511. One-gift alliance opportunities on the fixed H507 v18 histories.

Each observation is [turn, offered crossing, selected crossing, selected gift].
Vote dates are outcome-side timestamps only. No continuation is simulated.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from arb1324_transfer import subset
from arb1332_options import DATA as PANEL_DATA, PANEL, score as check_panel

DATA = Path(__file__).with_suffix(".jsonl")


def gift_options(mask, verb, f):
    # Verb 51 also includes pledges and major deals. Gifts encode cost/treasury
    # and its complement, positive influence gain, and a CS trait. Exclude
    # major deals with complementary costs using their fixed feature triples.
    cost, value, left, gain = (f[:, :, i] for i in (1, 2, 3, 4))
    ally, trait, gold = (f[:, :, i] for i in (9, 12, 14))
    def matches(first, second, fifth):
        return ((np.abs(f[:, :, 0] - first) < .001) & (np.abs(cost - second) < .001)
                & (np.abs(gain - fifth) < .001))

    pact = matches(.70, .20, .55)
    borders = matches(.45, .15, .45)
    gift = (mask & (verb == 51) & (cost > 0) & (np.abs(cost + left - 1) < .001)
            & (trait >= .49) & (gold >= .249) & (gain > 0)
            & ((ally == 0) | (ally == 1)) & ~pact & ~borders)
    # The generator sets .80 on a new alliance, .60 on maintenance
    # and .20 otherwise. A positive WL bonus can apply to the first two.
    crossing = gift & (ally == 0) & (value > .79)
    # Independent check from influence and gap (both divided by 60).
    # Only compare where the encoded gain has not hit the clipping limit.
    gap = f[:, :, 7]
    check = gift & (gain < 2)
    by_gap = (ally == 0) & (np.rint(gain * 60) >= np.rint(gap * 60))
    assert np.array_equal(crossing[check], by_gap[check])
    return gift, crossing


def extract(panel):
    for wave, iteration, _, _ in PANEL:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        meta = json.loads((root / "manifest.json").read_text())
        assert meta["engine_env"]["CIV5_FC_V18_CS_GIFT_UNCAP"] == "1"
        group = [r for r in panel if r["wave"] == wave]
        with np.load(root / f"iter_{iteration:04d}/batch.npz") as z:
            ep, seed, sub, act, turn = (z[k] for k in (
                "episode_id", "source_seed", "sub_id", "chosen_idx", "turn"))
            idx = np.flatnonzero((sub == 12) & np.isin(seed, [r["seed"] for r in group]))
            mask, verb, feat = (subset(z, k, idx) for k in ("cand_mask", "cand_verb", "cand_feat"))
            selected = np.arange(len(idx)), act[idx]
            assert (act[idx] >= 0).all() and mask[selected].all() and np.isfinite(feat).all()
            gifts, reach = gift_options(mask, verb, feat.astype(np.float32))
            any_offer = gifts.any(axis=1)
            for row in group:
                take = ep == row["episode"]
                assert row["engine"] == meta["engine_sha256"]
                assert np.all(seed[take] == row["seed"]) and turn[take][-1] == row["end"]
                keep = take[idx] & any_offer
                events = np.column_stack((turn[idx][keep], reach[keep].any(axis=1),
                                          reach[selected][keep], gifts[selected][keep]))
                yield dict(wave=wave, episode=row["episode"], gifts=events.astype(int).tolist())


def score(panel, data):
    check_panel(panel)
    assert len(panel) == len(data) == 236
    assert len({(r["wave"], r["episode"]) for r in data}) == len(data)
    groups = {}
    for row, record in zip(panel, data):
        assert (row["wave"], row["episode"]) == (record["wave"], record["episode"])
        votes = [v for v, _ in row["vote"]]
        flags = dict(ballot=bool(votes), supplied=False, offered=False,
                     selected=False, missed=False, earlier=False, any_miss=False)
        for t, offer, pick, gift in record["gifts"]:
            assert 0 <= t <= row["end"] and {pick, offer, gift} <= {0, 1} and pick <= min(offer, gift)
            if offer and not pick:
                flags["any_miss"] = True
                flags["earlier"] |= any(t < v for v in votes)
            if any(1 <= v-t <= 20 for v in votes):
                flags["supplied"] = True
                flags["offered"] |= bool(offer)
                flags["selected"] |= bool(pick)
                flags["missed"] |= bool(offer and not pick)
        flags["missed_without_selection"] = flags["missed"] and not flags["selected"]
        groups.setdefault((row["difficulty"], row["seed"]), []).append(flags)

    def summarize(d):
        g = [rr for (difficulty, _), rr in groups.items() if d is None or difficulty == d]
        rows = [r for rr in g for r in rr]
        result = dict(seeds=len(g), episodes=len(rows))
        for key in rows[0]:
            result[key] = sum(r[key] for r in rows)
            result[key + "_share"] = sum(sum(r[key] for r in rr)/len(rr) for rr in g)/len(g)
        return result

    stats = {name: summarize(d) for d, name in [(None, "all"), (2, "emperor"), (3, "immortal"), (4, "deity")]}
    stats["passed"] = stats["all"]["missed_share"] >= .15
    return stats


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    panel = list(map(json.loads, PANEL_DATA.read_text().splitlines()))
    if args.extract:
        records = list(extract(panel))
        score(panel, records)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(score(panel, list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
