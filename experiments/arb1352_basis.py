"""H557. Can one added PLAN token express a paired technology and build goal?

Run with PYTHONPATH=scripts:src and native control traces. Slot zero is scratch
space in a private model copy. No checkpoint or replay history is modified.
"""
import copy
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from arb1325_opening import ACTION, WORLD, digest, policy, score
from fc_depth_expansion import _native_trace_batches


def menus(folder, start):
    for seed in range(start, start + 36):
        path = Path("/dev/shm") / folder / f"base_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["final_turn"] == 51 and audit["seat"] == 0
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        choices = list(map(json.loads, (path / "choices.jsonl").read_text().splitlines()))
        scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
                  if s.startswith("[fc_scores]")]
        assert len(scores) == len(choices)
        picks = []
        for sub, lo, hi, tag in [(0, 14, 30, "TECH_WRITING"), (1, 25, 51, "BUILDING_LIBRARY")]:
            for i, x in enumerate(choices):
                tags = [c["tag"] for c in x["candidates"]]
                if x["sub_id"] == sub and lo <= x["turn"] <= hi and tag in tags:
                    assert tags.count(tag) == 1 and x["origin"] == "neural" and x["seat"] == 0
                    picks.append((i, tags.index(tag)))
                    break
        if not picks:
            continue
        rows = _native_trace_batches(path / "g.fct1", max(i for i, _ in picks) + 1)
        for i, target in picks:
            row, line, x = rows[i], scores[i], choices[i]
            assert list(map(int, line[:5])) == [x["turn"], 0, x["sub_id"], x["actor_id"], len(x["candidates"])]
            assert row["sub_id"].item() == x["sub_id"]
            ref = torch.tensor(list(map(float.fromhex, line[5:])))
            assert len(ref) == len(x["candidates"]) and ref.argmax().item() == x["chosen_idx"]
            yield dict(seed=seed, turn=x["turn"], sub=x["sub_id"], row=row, ref=ref, target=target)


def evaluate(net, row, plans):
    inputs = {k: row[k].expand(len(plans), *row[k].shape[1:]) for k in set(WORLD + ACTION)}
    h, _, used = net.encode_world(*(inputs[k] for k in WORLD), map_w=row["map_w"],
                                  use_sdpa=False, plan_probs_override=plans)
    assert torch.equal(used, plans)
    return score(net, dict(inputs, h=h, map_w=row["map_w"]))


@torch.no_grad()
def native(net, examples):
    for x in examples:
        row = x["row"]
        logits = evaluate(net, row, torch.cat([row["plan_probs"], torch.eye(10)]))
        x["error"] = (logits[0] - x["ref"]).abs().max().item()
        assert x["error"] < 5e-5 and logits[0].argmax() == x["ref"].argmax(), x["seed"]
        x["native"] = logits[1:].argmax(1).tolist()


def fit(base, examples, random_labels):
    net = copy.deepcopy(base)
    net.plan_basis[0].copy_(base.plan_basis.mean(0))
    opt = torch.optim.Adam([net.plan_basis.requires_grad_(True)], lr=.025)
    rng = torch.Generator().manual_seed(1352)
    labels = [torch.randint(len(x["ref"]), (), generator=rng).item()
              if random_labels else x["target"] for x in examples]
    counts = [sum(x["sub"] == s for x in examples) for s in range(2)]
    assert min(counts) >= 18
    for _ in range(8):
        opt.zero_grad()
        for x, target in zip(examples, labels):
            if len(x["ref"]) < 2:
                continue
            logits = evaluate(net, x["row"], torch.eye(10)[:1])[0]
            best_other = torch.cat((logits[:target], logits[target+1:])).amax()
            loss = F.relu(.75 + best_other - logits[target]) / counts[x["sub"]]
            loss.backward()
        assert torch.isfinite(net.plan_basis.grad).all() and not net.plan_basis.grad[1:].any()
        opt.step()
    assert torch.equal(net.plan_basis[1:], base.plan_basis[1:])
    return net.requires_grad_(False)


def balanced(xs, correct):
    rates = [mean(int(correct(x)) for x in xs if x["sub"] == s) for s in range(2)]
    return dict(writing=rates[0], library=rates[1], balanced=mean(rates))


def report(xs, best):
    results = {key: balanced(xs, lambda x: x[key] == x["target"])
               for key in ("champion", "learned", "null")}
    results["shared"] = balanced(xs, lambda x: x["native"][best] == x["target"])
    results["any_native"] = balanced(xs, lambda x: x["target"] in x["native"])
    n = [sum(x["sub"] == s for x in xs) for s in range(2)]
    trained = results["learned"]
    passed = (min(n) >= 18 and min(trained["writing"], trained["library"]) >= .8
              and trained["balanced"] >= .1 + max(results[k]["balanced"] for k in ("shared", "null")))
    return dict(n=n, best=best, scores=results, passed=passed, parity=max(x["error"] for x in xs))


def main():
    torch.set_num_threads(1)
    cert = json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())
    ck = Path(cert["checkpoint"])
    assert cert["arm_ok"] and digest(ck) == cert["checkpoint_sha256"]
    base = policy(ck)
    train = list(menus("arb1347", 1392001))
    native(base, train)
    best = max(range(10), key=lambda j: balanced(train, lambda x: x["native"][j] == x["target"])["balanced"])
    print("train", len(train), "best category", best, flush=True)
    models = {"learned": fit(base, train, False), "null": fit(base, train, True)}
    print("fit complete", flush=True)
    test = list(menus("arb1352", 1449001))
    native(base, test)
    assert not {x["seed"] for x in test}.intersection(x["seed"] for x in train)
    out = []
    for xs, split in ((train, "train"), (test, "test")):
        for x in xs:
            x["champion"] = x["ref"].argmax().item()
            for key, net in models.items():
                x[key] = evaluate(net, x["row"], torch.eye(10)[:1]).argmax().item()
            out.append(dict(split=split, **{k: v for k, v in x.items() if k not in ("row", "ref")}))
        print(split, json.dumps(report(xs, best)), flush=True)
    Path(__file__).with_suffix(".jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
