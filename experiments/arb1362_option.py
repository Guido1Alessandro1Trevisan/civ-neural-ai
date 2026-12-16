"""H585. Can a supplied public negotiation phase control a frozen policy?

Run after arb1362_rival.py. These menus are synthetic stress tests. They
do not assert item legality, affordability at execution or rival acceptance.
They use stored behavior memory and no outcome or critic labels.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from arb1352_basis import digest, evaluate, policy
from arb1362_rival import OUT, continuous
from fc_real_bnw_rl import _unpack_rel_2bit_varlen_gpu


def menu(z):
    """Approximate the shared public features and vary only the order of terms."""
    length, slot = int(z["world_len"]), int(z["slot"])
    assert slot < length and z["world_type"][slot] == 5 and z["world_mask"][slot]
    emp, opp = z["world_feat"][[0, slot]].astype(float)
    assert opp[1] == 1 and emp[15] == .25
    # Inverse tier and reciprocal capped score are approximations. Assume
    # unseen capital, eight war turns, eight turns of contact, no denunciation.
    tier = min((.30, .55, .78, 1., 1.35, 1.9, 3.), key=lambda x: abs(x-opp[5]))
    ratio = dict(zip((.30,.55,.78,1.,1.35,1.9,3.), (3.,1.9,1.35,1.,.78,.55,.30)))[tier]
    shared = [1., 8/30, ratio, 1/max(.2, opp[4]), .75, 0., 0., 0.,
              min(2., opp[7]*round(np.expm1(emp[2]*3))/10), 8/50]
    cost = 4 if z["cash"] else 1
    weak = max(0., 1-ratio)
    base = [8/50+weak, .60 if ratio > 1.35 else .05, weak+.40*(emp[10] < 0)]
    free = base + [1., .25, 0.]
    paid = base + [.75, .25, cost*.25]
    paid[1] += .12*cost
    wait = [.2, 0., 0., .5, 0., 0.]
    actor = list(emp[[0,1,4,5,8,10,15,21]]) + [0.]*7 + [12/15]
    plan = torch.tensor(z["plan_probs"]).float()
    assert abs(plan.sum()-1) < .001
    return dict(world_feat=torch.tensor(z["world_feat"][:length]).float()[None],
                world_type=torch.tensor(z["world_type"][:length])[None],
                world_mask=torch.tensor(z["world_mask"][:length]).bool()[None],
                world_hex_qr=torch.tensor(z["world_hex_qr"][:length])[None],
                world_rel=_unpack_rel_2bit_varlen_gpu(torch.tensor(z["world_rel_packed"])[None],
                                                     l_trim=length),
                mem_prev=torch.tensor(z["mem_prev"]).float()[None],
                plan_probs=plan[None]/plan.sum(), map_w=int(z["map_w"]),
                act_feat=torch.tensor([actor], dtype=torch.float32), act_qr=torch.full((1,2), -1),
                sub_id=torch.tensor([12]), cand_verb=torch.tensor([[48,49,49]]),
                cand_ptr=torch.full((1,3), slot), cand_rel_qr=torch.full((1,3,2), 9999),
                cand_feat=torch.tensor([[a+shared for a in (wait,free,paid)]], dtype=torch.float32),
                cand_mask=torch.ones((1,3), dtype=torch.bool))


@torch.no_grad()
def encode(net, row):
    captures = []
    handle = net.logit_norm.register_forward_hook(lambda m, args, out: captures.append(out))
    try:
        scores = evaluate(net, row, torch.cat([row["plan_probs"], torch.eye(10)]))
    finally:
        handle.remove()
    features, = captures
    assert torch.isfinite(scores).all() and features.shape == (11, 3, 128)
    return scores, features[0].double()


def fit(x, seeds, shuffle):
    """Two linear scores on nonlinear candidate states. Equal weight per source."""
    counts = Counter(seeds)
    weights = torch.tensor([1/(len(counts)*counts[s]) for s in seeds], dtype=x.dtype)
    y = torch.tensor([[1, 2]]*len(x))
    if shuffle:
        rng = np.random.default_rng(1362)
        swap = {s: bool(rng.integers(2)) for s in sorted(counts)}
        y[[swap[s] for s in seeds]] = torch.tensor([2, 1])
    w = torch.zeros(128, 2, dtype=x.dtype, requires_grad=True)
    solver = torch.optim.LBFGS([w], max_iter=160, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        loss = weights @ F.cross_entropy(x @ w, y, reduction="none").mean(1) + .001*w.square().sum()
        loss.backward()
        return loss

    solver.step(closure)
    closure()
    assert w.grad.norm() < .001
    return w.detach()


def report(rows):
    seeds = sorted({r["seed"] for r in rows})

    def rate(key):
        return mean(mean(int(r[key]) for r in rows if r["seed"] == s) for s in seeds)

    scores = {key: rate(key) for key in ("native_both", "learned_both", "null_both")}
    return dict(eligible=len(rows), sources=len(seeds), stored_plan_choices=Counter(
                ("wait", "free", "paid")[r["base"]] for r in rows),
                native_paid_possible=sum(2 in r["native"] for r in rows),
                native_free_possible=sum(1 in r["native"] for r in rows),
                max_order_error=max(r["error"] for r in rows), **scores,
                passed=len(seeds) >= 10 and scores["learned_both"] >= .9 and
                scores["learned_both"] >= .2+max(scores["native_both"], scores["null_both"]))


def main():
    torch.set_num_threads(1)
    ck = OUT.parent/"arb1349/cert/control/summary.json"
    path = Path(json.loads(ck.read_text())["checkpoint"])
    assert digest(path) == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
    net = policy(path)
    rows, states = [], []
    for r in map(json.loads, (OUT/"rivals.jsonl").read_text().splitlines()):
        if not r["funded"] or not continuous(r):
            continue
        with np.load(OUT/f"{r['wave']}_{r['episode']}.npz") as z:
            assert int(z["seed"]) == r["seed"]
            batch = menu(z)
        a, x = encode(net, batch)
        b, y = encode(net, {k: v.flip(1) if k.startswith("cand_") else v for k,v in batch.items()})
        err = (a-b.flip(1)).abs().max().item()
        assert err < 5e-5 and torch.equal(a.argmax(1), 2-b.argmax(1))
        base, *native = a.argmax(1).tolist()
        rows.append(dict(seed=r["seed"], wave=r["wave"], episode=r["episode"], base=base,
                         native=native, native_both={1,2}.issubset(native), error=err))
        states.append(torch.stack([x, y.flip(0)]))
    X = torch.stack(states)
    seeds = sorted({r["seed"] for r in rows})
    for fold in range(5):
        test = [j for j,r in enumerate(rows) if r["seed"] in seeds[fold::5]]
        train = sorted(set(range(len(rows))) - set(test))
        ids = [rows[j]["seed"] for j in train]
        assert set(ids).isdisjoint(seeds[fold::5])
        for key in ("learned", "null"):
            w = fit(X[train,0], ids, key == "null")
            for j, pred in zip(test, (X[test] @ w).argmax(2).tolist(), strict=True):
                assert pred[0] == pred[1]
                rows[j][key] = pred[0]
                rows[j][key+"_both"] = pred[0] == [1,2]
    (OUT/"choices.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(json.dumps(report(rows), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable trace validation")
    main()
