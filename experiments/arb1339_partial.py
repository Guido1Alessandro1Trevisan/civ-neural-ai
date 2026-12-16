"""H524. Conditional PLAN derivatives for the H523 production probes.

Recompute with PYTHONPATH=scripts:src. The transition labels are inferred at
the frozen actor, then held fixed. GRU inputs and each unsupported state are
constants. Results do not justify replaying a changed actor from a stale trace.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import arb1339_plan as full

DATA = Path(__file__).with_suffix(".jsonl")


def truncated(modes, fresh, stored):
    p = None
    steps = 0
    for i, mode in enumerate(modes):
        if mode == "fresh":
            p, steps = fresh[i], 1
        elif mode == "ema":
            p, steps = full.blend(p, fresh[i]), steps + 1
        elif mode in ("ambiguous", "missing"):
            p, steps = stored[i].detach(), 0
        elif mode != "hold":
            raise ValueError(mode)
    return p, steps


def central(modes, logits, stored, upstream):
    """Float64 finite differences of the selector contracted with dLoss/dPLAN."""
    def value(delta):
        z = logits + delta
        e = np.exp(z - z.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        p = None
        for i, mode in enumerate(modes):
            if mode == "fresh":
                p = probs[i]
            elif mode == "ema":
                p = (17 * p + 3 * probs[i]) / 20
                p = p / p.sum()
            elif mode != "hold":
                p = stored[i]
        return p @ upstream
    eps = 1e-4
    return np.array([(value(d)-value(-d))/(2*eps) for d in eps*np.eye(logits.shape[1])])


def measure(net, row):
    path = Path(f"/dev/shm/arb1333/base_{row['seed']}")
    stream = full.read_cpp_fct1_stream((path/"g.fct1").read_bytes(), allow_truncated=False)
    idx = next(i for i, d in enumerate(stream.decisions)
               if 20 <= d.turn <= 50 and d.sub_id == 1 and d.num_cands > 1)
    dec = stream.decisions[idx]
    assert dec.turn == row["turn"]
    j = stream.world_index_by_seat_epoch[0, dec.world_epoch_id]
    ws = stream.worlds[:j+1]
    stored = torch.from_numpy(np.stack([w.plan_probs for w in ws]))
    emp = torch.from_numpy(np.stack([w.feat[0] for w in ws]))
    mem = torch.from_numpy(np.stack([w.mem for w in ws]))
    h = net.world_in_fc2(F.silu(net.world_in_fc1(F.pad(emp, (0, 8)))))
    logits = net.plan_fc2(F.silu(net.plan_fc1(torch.cat([h, mem], 1))))
    fresh = logits.softmax(-1)
    modes = full.classify(fresh.detach(), stored)
    p, steps = truncated(modes, fresh, stored)
    batch = full._native_trace_batches(path / "g.fct1", idx+1)[idx]
    batch["world_feat"] = F.pad(batch["world_feat"], (0, 8))
    lines = [s.split()[1:] for s in (path/"game.log").read_text().splitlines() if s.startswith("[fc_scores]")]
    ref = torch.tensor(list(map(float.fromhex, lines[idx][5:])))
    # Isolate the downstream action derivative to check the selector Jacobian.
    leaf = p.detach().requires_grad_()
    h, _, used = net.encode_world(*(batch[k] for k in full.WORLD), map_w=batch["map_w"],
                                   plan_probs_override=leaf[None], use_sdpa=False)
    assert torch.equal(used[0], leaf)
    action = full.score(net, dict(batch, h=h))[0]
    loss = -F.log_softmax(action, 0)[dec.chosen_idx]
    upstream, = torch.autograd.grad(loss, leaf)
    if p.requires_grad:
        derivative, = torch.autograd.grad(p, net.plan_fc2.bias, upstream)
    else:
        derivative = torch.zeros_like(net.plan_fc2.bias)
    numerical = central(modes, logits.detach().double().numpy(), stored.double().numpy(),
                        upstream.double().numpy())
    return dict(seed=row["seed"], turn=dec.turn, updates=steps,
                last_transition=next(k for k in reversed(modes) if k != "hold"),
                action_match=action.argmax().item() == dec.chosen_idx,
                plan_error=float((p.detach()-stored[-1]).abs().max()),
                logit_error=float((action.detach()-ref).abs().max()),
                grad_norm=float(derivative.norm()),
                max_grad_error=float(np.max(np.abs(numerical-derivative.numpy()))))


def report(rows):
    assert [r["seed"] for r in rows] == list(full.SEEDS)
    worst = {k: max(r[k] for r in rows) for k in ("plan_error", "logit_error", "max_grad_error")}
    matches = sum(r["action_match"] for r in rows)
    active = sum(r["grad_norm"] > 1e-7 for r in rows)
    passed = (active >= 30 and matches == 36 and worst["logit_error"] < 5e-5
              and worst["max_grad_error"] < 1e-6)
    return dict(worst=worst, matches=matches, active=active,
                median_updates=float(np.median([r["updates"] for r in rows])), passed=passed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    net = full.selector()
    rows = [measure(net, r) for r in full.read(full.DATA)]
    result = report(rows)
    DATA.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    print(json.dumps(result, indent=2))
