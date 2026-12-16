"""Transfer legal research priorities on archived menus. PYTHONPATH=scripts:src."""
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from arb1325_opening import CHAMPION, WORLD, digest, pack, policy, score
from arb1329_recovery import read
from fc_depth_expansion import _native_trace_batches

PLAN = [x["tag"] for x in read(Path(__file__).with_name("arb1333_construction.jsonl"))]


@torch.no_grad()
def menus(net, root, seeds, horizon):
    rows = []
    for seed in seeds:
        path = Path("/dev/shm") / root / f"base_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["final_turn"] > horizon and audit["seat"] == 0
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        choices = read(path / "choices.jsonl")
        assert all(x["origin"] == "neural" for x in choices)
        indices = [i for i, x in enumerate(choices) if x["sub_id"] == 0 and x["turn"] <= horizon]
        scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
                  if s.startswith("[fc_scores]")]
        assert len(scores) == len(choices)
        batches = _native_trace_batches(path / "g.fct1", max(indices) + 1)
        for i in indices:
            b, x, line = batches[i], choices[i], scores[i]
            tags = [c["tag"] for c in x["candidates"]]
            assert list(map(int, line[:5])) == [x["turn"], 0, 0, x["actor_id"], len(tags)]
            assert b["sub_id"].item() == 0
            h, _, plan = net.encode_world(*(b[k] for k in WORLD), map_w=b["map_w"],
                                          use_sdpa=False, plan_probs_override=b["plan_probs"])
            assert torch.equal(plan, b["plan_probs"])
            ref = torch.tensor(list(map(float.fromhex, line[5:])))
            logits = score(net, dict(b, h=h))[0]
            err = (logits - ref).abs().max().item()
            assert err < 5e-5 and logits.argmax() == ref.argmax() == x["chosen_idx"]
            target = next((tags.index(t) for t in PLAN if t in tags), x["chosen_idx"])
            rows.append(dict(b, h=h, ref=ref, opening=True, seed=seed, error=err,
                             target=target, tag=tags[target]))
    assert {x["seed"] for x in rows} == set(seeds)
    return rows


def fit(net, rows, random_labels):
    params = [net.sub_film_beta.weight, net.sub_film_gamma.weight]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=.035)
    batch = pack(rows)
    target = batch["target"]
    if random_labels:
        rng = torch.Generator().manual_seed(1333)
        target = torch.multinomial(batch["cand_mask"].float(), 1, generator=rng).flatten()
    for _ in range(100):
        loss = F.cross_entropy(score(net, batch), target)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


@torch.no_grad()
def evaluate(net, rows):
    wrong = Counter()
    for row in rows:
        logits = score(net, row)[0]
        assert torch.isfinite(logits).all()
        if int(logits.argmax()) != row["target"]:
            wrong[row["seed"]] += 1
    return dict(exact=len({x["seed"] for x in rows}) - len(wrong),
                hits=len(rows) - sum(wrong.values()), errors_by_seed=wrong)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    parent = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(parent) == CHAMPION
    net = policy(parent)
    train = menus(net, "arb1309", range(1392001, 1392013), 45)
    test = menus(net, "arb1312", range(1412001, 1412037), 20)
    result = dict(max_error=max(x["error"] for x in train + test))
    for name, rows in (("train", train), ("test", test)):
        result[name] = dict(n=len(rows), targets=Counter(r["tag"] for r in rows))
    for name, model in (("parent", net), ("student", fit(policy(parent), train, False)),
                        ("random", fit(policy(parent), train, True))):
        for group, rows in (("train", train), ("test", test)):
            result[group][name] = evaluate(model, rows)
    z = result["test"]
    result["passed"] = z["student"]["exact"] >= max(30, 18 + max(z[k]["exact"] for k in ("parent", "random")))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
