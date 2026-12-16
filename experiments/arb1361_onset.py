"""H583. Frozen capital-risk rankings when a major war first appears.

Use PYTHONPATH=scripts:src on the controller. The input to the critics ends
at the first observed wartime decision. Future funding and loss flags are
evaluation labels only. The +8 diagnostic does not require surviving to +11.
"""
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from arb1324_transfer import subset
from arb1350_armistice import DATA, WAVES

ROOT = Path("runs/arb1226_imm_deity_critic_v2_a100")


def extract():
    import torch
    from fc_critic_awr_distill import load_frozen_value_critic
    from fc_train_value_critic import _predict_all

    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    archive = list(map(json.loads, DATA.read_text().splitlines()))
    seeds = {r["seed"] for r in archive}
    assert len(archive) == 192 and len(seeds) == 36
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for name in manifest["tr_paths"] + manifest["va_paths"]:
        path = Path("runs") / name.split("/runs/")[1]
        with np.load(path) as z:
            assert seeds.isdisjoint(z["source_seed"])
    ck = Path(json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())["checkpoint"])
    critics = {k: load_frozen_value_critic(ROOT/f"critic_{k}.pt", ck, cpu) for k in ("real", "perm")}
    for wave in WAVES:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        receipt = json.loads((root/"iterations.jsonl").read_text().splitlines()[-1])
        assert receipt["telemetry"]["cp_leak"] == 0
        episodes = {r["episode"]: r["seed"] for r in archive if r["wave"] == wave}
        with np.load(root / f"iter_{receipt['iteration']:04d}/batch.npz") as z:
            ep, seed, t, diff = (z[k] for k in ("episode_id", "source_seed", "turn", "diff_id"))
            first = np.flatnonzero(np.isin(ep, list(episodes)) & (t <= 100) &
                                   np.r_[True, (t[1:] != t[:-1]) | (ep[1:] != ep[:-1])])
            assert (diff[first] == 4).all() and set(ep[first]) == set(episodes)
            wf = subset(z, "world_feat", first)
            assert wf.shape[2] in (24, 32) and np.isfinite(wf).all()
            frames = {}
            for i, j in enumerate(first):
                assert episodes[ep[j]] == seed[j]
                frames.setdefault(ep[j], {})[int(t[j])] = i
            records, pos = [], []
            for eid, turns in frames.items():
                assert min(turns) == 0
                onset = next((u for u, i in turns.items() if wf[i, 0, 15] > 0), None)
                if onset is None:
                    continue
                pos.append(turns[onset])
                funded = None
                if all(u in turns and wf[turns[u], 0, 15] > 0 for u in range(onset, onset+9)):
                    gold, income = wf[turns[onset+8], 0, 4:6].astype(float)
                    funded = bool(gold*8 >= math.log1p(39.5) or income*100 >= .5)
                records.append(dict(wave=wave, episode=int(eid), seed=episodes[eid],
                                    turn=onset, funded=funded))
            if not records:
                continue
            idx = first[pos]
            assert (np.diff(idx) > 0).all()
            inputs = {k: subset(z, k, idx) for k in (
                "world_mask", "world_type", "world_hex_qr", "world_len",
                "world_rel_packed", "mem_prev", "map_w")}
            # arb1226 uses the shared v17 channels and the recorded policy memory.
            inputs.update(world_feat=wf[pos, :, :24], turn=t[idx], diff_id=diff[idx])
            assert (inputs["world_mask"][:, 0] == 1).all() and (inputs["world_type"][:, 0] == 0).all()
            for name, model in critics.items():
                _, score = _predict_all(model, inputs, device=cpu, batch_size=1, use_bf16=False)
                assert np.isfinite(score).all()
                for row, logit in zip(records, score, strict=True):
                    row[name] = float(logit)
            for row, valid, y in zip(records, z["cap_risk_20t_valid"][idx],
                                     z["cap_risk_20t_label"][idx], strict=True):
                assert not valid or y in (0, 1)
                yield dict(row, label=int(y) if valid else None)


def report(rows):
    assert len({(r["wave"], r["episode"]) for r in rows}) == len(rows)
    def auc(group, key):
        pairs = product([r[key] for r in group if r["label"] == 1],
                        [r[key] for r in group if r["label"] == 0])
        votes = [(a > b) + .5*(a == b) for a, b in pairs]
        return mean(votes) if votes else None

    by_seed = {}
    for seed in sorted({r["seed"] for r in rows}):
        group = [r for r in rows if r["seed"] == seed]
        scores = [auc(group, k) for k in ("real", "perm")]
        if scores[0] is not None:
            by_seed[seed] = scores
    wins = sum(a > b for a, b in by_seed.values())
    losses = sum(a < b for a, b in by_seed.values())
    n = wins + losses
    p = sum(math.comb(n, i) for i in range(wins, n+1)) / 2**n
    real, perm = [mean(x) for x in zip(*by_seed.values())] if by_seed else (None, None)
    pos = [r for r in rows if r["label"] == 1]
    return dict(onsets=len(rows), valid=sum(r["label"] is not None for r in rows),
                positive=len(pos), positive_with_window=sum(r["funded"] is not None for r in pos),
                positive_funded=sum(r["funded"] is True for r in pos),
                pooled=[auc(rows, k) for k in ("real", "perm")],
                mixed=len(by_seed), within=[real, perm], wins=wins, losses=losses,
                p_upper=p, by_seed=by_seed,
                passed=len(by_seed) >= 10 and real > .62 and real-perm >= .10 and p < .05)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    rows = list(extract())
    result = report(rows)
    Path("runs/arb1361/onset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(json.dumps(result, indent=2))
