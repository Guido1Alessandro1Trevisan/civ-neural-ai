"""Compare two commands at the first Tradition fork. Run with PYTHONPATH=scripts:src.

Each command gets one independent PLAN embedding or separate policy FiLM rows.
The recorded PLAN remains in effect in the FiLM arm. No selector, export or
in-game routing. The two methods have different numbers of trainable weights.
"""
from copy import deepcopy
import json
from pathlib import Path
import random

import torch
from torch.nn.functional import cross_entropy

from arb1330_plan import ACTION, CHAMPION, WORLD, digest, policy, probe, score


def collect(net, folder, first):
    rows = [probe(net, Path(f"/dev/shm/{folder}/base_{s}"), training_row=True)
            for s in range(first, first + 36)]
    assert len({r["map_w"] for r, _, _ in rows}) == 1
    data = {k: torch.cat([r[k] for r, _, _ in rows])
            for k in set(WORLD + ACTION + ("plan_probs",))}
    data["map_w"] = rows[0][0]["map_w"]
    return data, torch.tensor([y for _, y, _ in rows]), max(e for _, _, e in rows)


def forward(net, data, method):
    plan = data["plan_probs"]
    if method == "world":
        plan = torch.zeros_like(plan)
        plan[:, 0] = 1
    h, _, used = net.encode_world(*(data[k] for k in WORLD), map_w=data["map_w"],
                                  use_sdpa=False, plan_probs_override=plan)
    assert torch.equal(used, plan)
    return score(net, dict(data, h=h))


def fit(base, data, y, method):
    net = deepcopy(base)
    if method == "world":
        with torch.no_grad():
            net.plan_basis[0].copy_(base.plan_basis.mean(0))
        params = [net.plan_basis]
        active = 0
    else:
        params = [net.sub_film_gamma.weight, net.sub_film_beta.weight]
        active = 6
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=.03)
    for _ in range(32):
        opt.zero_grad()
        loss = cross_entropy(forward(net, data, method), y)
        assert torch.isfinite(loss)
        loss.backward()
        for p in params:
            assert torch.isfinite(p.grad).all()
            assert not p.grad[:active].any() and not p.grad[active + 1:].any()
        opt.step()
    return net.requires_grad_(False)


def main():
    ck = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == CHAMPION
    parent = policy(ck)
    train, y, err = collect(parent, "arb1309", 1392001)
    swaps = sorted(random.Random(1330).sample(range(36), 18))
    null = y.clone()
    null[swaps] = null[swaps].flip(1)
    arms = {}
    for method in ("world", "film"):
        for name, labels in [("teacher", y), ("null", null)]:
            arms[method, name] = [fit(parent, train, t, method) for t in labels.T]
    test, target, held_error = collect(parent, "arb1312", 1412001)
    result = dict(max_error=max(err, held_error), swaps=swaps)
    for (method, name), models in arms.items():
        logits = torch.stack([forward(net, test, method) for net in models], 1)
        assert torch.isfinite(logits).all()
        correct = logits.argmax(-1) == target
        result[f"{method}_{name}"] = dict(dual=int(correct.all(1).sum()),
                                          each=correct.sum(0).tolist(), correct=correct.tolist())
    dual = result["film_teacher"]["dual"]
    result["passed"] = (dual >= 30 and dual >= result["world_teacher"]["dual"] + 6
                        and dual >= result["film_null"]["dual"] + 6)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(main(), indent=2))
