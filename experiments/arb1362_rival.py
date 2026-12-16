"""H584. Identify a continuing rival using its public player ID, not its slot.

Run from the controller with PYTHONPATH=scripts:src. Only H585 needs the
frozen +8 frames. Outcome labels are never included in those inputs.
"""
import json
import math
from pathlib import Path

import numpy as np

from arb1324_transfer import subset
from arb1350_armistice import DATA, WAVES

OUT = Path("runs/arb1362")


def extract():
    source = list(map(json.loads, DATA.read_text().splitlines()))
    assert len(source) == 192 and len({r["seed"] for r in source}) == 36
    for wave in WAVES:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        rec = json.loads((root/"iterations.jsonl").read_text().splitlines()[-1])
        assert rec["telemetry"]["cp_leak"] == 0
        bank = {r["episode"]: r["seed"] for r in source if r["wave"] == wave}
        with np.load(root/f"iter_{rec['iteration']:04d}/batch.npz") as z:
            ep, seed, diff, t, y, v = (z[k] for k in (
                "episode_id", "source_seed", "diff_id", "turn",
                "cap_risk_20t_label", "cap_risk_20t_valid"))
            first = np.flatnonzero(np.isin(ep, list(bank)) & (t <= 100) &
                                   np.r_[True, (t[1:] != t[:-1]) | (ep[1:] != ep[:-1])])
            assert (diff[first] == 4).all() and set(ep[first]) == set(bank)
            wf, ty, mask = (subset(z, k, first) for k in ("world_feat", "world_type", "world_mask"))
            assert (mask[:, 0] == 1).all() and (ty[:, 0] == 0).all()
            select, frames = [], []
            for eid, s in bank.items():
                pos = np.flatnonzero(ep[first] == eid)
                assert (seed[first[pos]] == s).all()
                by_turn = {int(t[first[j]]): int(j) for j in pos}
                assert len(pos) == len(by_turn) and min(by_turn) == 0
                turn = next((u for u, j in by_turn.items() if wf[j, 0, 15] > 0), None)
                if turn is None:
                    continue
                idx = first[by_turn[turn]]
                assert v[idx] and y[idx] in (0, 1)
                # A valid negative at -8 excludes captures through +12 inclusive.
                prior = first[by_turn[turn-8]] if turn-8 in by_turn else None
                lead = None if prior is None or not v[prior] else bool(y[prior] == 0)
                row = dict(wave=wave, seed=s, episode=eid, turn=turn, loss=int(y[idx]),
                           lead=lead, funded=None, rivals=[])
                for u in range(turn, turn+9):
                    j = by_turn.get(u)
                    if j is None or not wf[j, 0, 15]:
                        break
                    slots = np.flatnonzero((ty[j] == 5) & (mask[j] == 1) & (wf[j, :, 1] == 1))
                    ids = wf[j, slots, 11].astype(float)*16
                    assert np.all(ids == ids.astype(int)) and len(set(ids)) == len(ids)
                    row["rivals"].append(sorted(map(int, ids)))
                else:
                    gold, income = wf[j, 0, 4:6].astype(float)
                    cash = gold*8 >= math.log1p(39.5)
                    row.update(funded=bool(cash or income*100 >= .5), cash=bool(cash))
                    if row["funded"] and continuous(row):
                        select.append(first[j])
                        frames.append((j, eid, int(slots[0]), s, cash))
                yield row
            if not select:
                continue
            order = np.argsort(select)
            indices = np.array(select)[order]
            extra = {k: subset(z, k, indices) for k in
                     ("world_rel_packed", "world_hex_qr", "world_len", "mem_prev", "map_w", "plan_probs")}
            for i, k in enumerate(order):
                j, eid, slot, s, cash = frames[k]
                np.savez(OUT/f"{wave}_{eid}.npz", world_feat=wf[j, :, :24], world_type=ty[j],
                         world_mask=mask[j], slot=slot, seed=s, cash=cash,
                         **{key: a[i] for key, a in extra.items()})


def continuous(row):
    ids = row["rivals"]
    return len(ids) == 9 and len(ids[0]) == 1 and all(x == ids[0] for x in ids)


def report(rows):
    losses = [r for r in rows if r["loss"]]
    funded = [r for r in rows if r["funded"]]
    eligible = [r for r in funded if continuous(r)]
    timely = [r for r in eligible if r["loss"] and r["lead"]]
    n = len({r["seed"] for r in timely})
    assert len(rows) == 84 and len(losses) == 21
    return dict(onsets=len(rows), losses=len(losses), funded=len(funded),
                funded_losses=sum(r["loss"] for r in funded),
                continuous_funded=len(eligible), continuous_losses=sum(r["loss"] for r in eligible),
                unknown_lead=sum(r["loss"] and r["lead"] is None for r in eligible),
                timely=len(timely), timely_sources=n, passed=len(timely) >= 10 and n >= 5)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable trace validation")
    rows = list(extract())
    (OUT/"rivals.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(report(rows), indent=2))
