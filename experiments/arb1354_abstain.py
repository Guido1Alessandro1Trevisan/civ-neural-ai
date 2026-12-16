"""H562. A learned defer action for six externally specified macro commands.

Run with PYTHONPATH=src on the controller. Only the candidate feature matrix
enters the encoder. The goal selects one column of scores. Index zero means
keep the incumbent. Scripted choices lack native records, so all banks use
the same rounded BC features, checked against FP32 wherever recorded.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

GOALS = ("TECH_WRITING", "BUILDING_LIBRARY", "UNIT_ARCHER", "BUILDING_WALLS",
         "UNIT_SETTLER", "UNIT_WORKER")
OUT = Path("runs/arb1354")


def read_bank(directory, arm, start):
    from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

    data = []
    for seed in range(start, start+36):
        path = Path("/dev/shm") / directory / f"{arm}_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["seat"] == 0 and audit["final_turn"] == 51
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (path/"game.log").read_text()
        stream = read_cpp_fct1_stream((path/"g.fct1").read_bytes(), allow_truncated=False)
        native = iter(stream.decisions)
        for r in map(json.loads, (path/"choices.jsonl").read_text().splitlines()):
            sub, t, candidates = r["sub_id"], r["turn"], r["candidates"]
            assert r["seat"] == 0 and r["origin"] in ("neural", "replay_script")
            if r["origin"] == "neural":
                dec = next(native)
                assert (dec.seat, dec.turn, dec.sub_id, dec.num_cands, dec.chosen_idx) == (
                    0, t, sub, len(candidates), r["chosen_idx"])
            else:
                assert arm == "plan" and sub in (0, 1)
            if sub not in (0, 1):
                continue
            feat = np.array([a["feat"] for a in candidates], dtype=np.float32)
            assert feat.shape == (len(candidates), 16) and np.isfinite(feat).all()
            if r["origin"] == "neural":
                assert np.allclose(feat, dec.cand_feat, atol=1e-5, rtol=6e-5)
            tags = [a["tag"] for a in candidates]
            assert all(tags.count(tag) <= 1 for tag in GOALS)
            y = [tags.index(tag)+1 if tag in tags else 0 for tag in GOALS]
            window = (14, 25)[sub] <= t <= (30, 44)[sub]
            scripted = arm == "plan" and window and y[sub] > 0
            assert scripted == (r["origin"] == "replay_script")
            if scripted:
                assert y[sub] == r["chosen_idx"] + 1
            data.append((seed, t, sub, window, feat, y))
        assert next(native, None) is None
    return data


def train(rows, shuffle=False):
    torch.manual_seed(1354)
    rng = np.random.default_rng(1354)
    x = torch.from_numpy(np.concatenate([r[4] for r in rows]))
    ys = []
    for *_, feat, labels in rows:
        target = np.arange(1, len(feat)+1)[:, None] == labels
        ys.append(rng.permutation(target) if shuffle else target)
    y = torch.from_numpy(np.concatenate(ys)).float()
    # Each score competes against a fixed zero. Pool identical inputs for
    # the exact full-batch binary loss, retaining duplicate counts.
    mean, scale = x.mean(0), x.std(0).clamp_min(.05)
    unique, idx, counts = torch.unique(x, dim=0, return_inverse=True, return_counts=True)
    target = torch.zeros(len(unique), len(GOALS)).index_add_(0, idx, y) / counts[:, None]
    inputs = (unique-mean)/scale
    assert y.sum(0).min() > 0
    loss = nn.BCEWithLogitsLoss(weight=counts[:, None].float()/counts.float().mean(),
                                pos_weight=((len(x)-y.sum(0))/y.sum(0)).sqrt())
    net = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 32),
                        nn.SiLU(), nn.Linear(32, len(GOALS)))
    opt = torch.optim.AdamW(net.parameters(), lr=.01)
    for _ in range(300):
        opt.zero_grad()
        value = loss(net(inputs), target)
        assert torch.isfinite(value)
        value.backward()
        opt.step()
    return net.eval(), mean, scale


@torch.no_grad()
def predict(model, features):
    net, mean, scale = model
    scores = net((torch.from_numpy(np.concatenate(features))-mean)/scale).numpy()
    assert np.isfinite(scores).all()
    menus = np.split(scores, np.cumsum(list(map(len, features)))[:-1])
    return [np.vstack((np.zeros(len(GOALS)), m)).argmax(0).tolist() for m in menus]


def summarize(rows, key):
    seeds = {r["seed"] for r in rows}
    assert len(seeds) == 36
    result = {}
    for j, tag in enumerate(GOALS):
        counts = {}
        for flag, kind in ((True, "choose"), (False, "defer")):
            group = [r for r in rows if r["sub"] == int(j != 0) and bool(r["y"][j]) == flag]
            hits = sum(r[key][j] == r["y"][j] for r in group)
            counts[kind] = [hits, len(group), len({r["seed"] for r in group})]
        result[tag] = counts
    failed = set()
    windows = [[0, 0] for _ in range(4)]
    for r in rows:
        if r["window"]:
            j = r["sub"]
            hit = r[key][j] == r["y"][j]
            if not hit:
                failed.add(r["seed"])
            count = windows[2*j+int(not r["y"][j])]
            count[0] += hit
            count[1] += 1
    return dict(goals=result, exact=len(seeds-failed), windows=windows,
                passed=all(nstarts >= 10 and hits >= (.9 if k == "choose" else .99)*n
                           for v in result.values() for k, (hits, n, nstarts) in v.items()))


def main():
    torch.set_num_threads(1)
    train_rows = read_bank("arb1347", "base", 1392001)
    models = dict(real=train(train_rows), null=train(train_rows, True))
    result = {}
    with (OUT/"decisions.jsonl").open("w") as out:
        for arm in ("base", "plan"):
            rows = read_bank("arb1352", arm, 1449001)
            features = [r[4] for r in rows]
            records = [dict(arm=arm, seed=s, turn=t, sub=j, window=w, y=y) for s,t,j,w,_,y in rows]
            for key, model in models.items():
                for r, prediction in zip(records, predict(model, features), strict=True):
                    r[key] = prediction
            for r in records:
                out.write(json.dumps(r)+"\n")
            result[arm] = {k: summarize(records, k) for k in models}
    z = result["plan"]
    result["passed"] = (all(v["real"]["passed"] for v in result.values()) and
                        z["real"]["exact"] >= 30 and z["real"]["exact"] > z["null"]["exact"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with trace checks enabled")
    main()
