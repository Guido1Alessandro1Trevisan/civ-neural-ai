"""H559. A shared action-side PLAN vector on H557's two frozen menu banks.

Run with PYTHONPATH=scripts:src on the controller. PLAN activation is supplied
for each probe. This does not learn a selector or modify the CVFC inference ABI.
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from arb1352_basis import digest, evaluate, menus, policy

OUT = Path(__file__).with_suffix(".jsonl")


@torch.no_grad()
def collect(net, bank, start):
    data = []
    for x in menus(bank, start):
        captures = []
        handle = net.logit_norm.register_forward_hook(lambda m, args, out: captures.append(out))
        try:
            row = x["row"]
            z = evaluate(net, row, row["plan_probs"])[0]
        finally:
            handle.remove()
        c, = captures
        assert c.shape == (1, len(z), 128) and row["cand_mask"].all()
        err = (z - x["ref"]).abs().max().item()
        assert err < 5e-5 and z.argmax() == x["ref"].argmax()
        data.append(dict(seed=x["seed"], turn=x["turn"], sub=x["sub"], error=err,
                         target=x["target"], logits=z.double(), features=c[0].double()))
    return data


def fit(data, random_labels):
    # Convex, equally weighted by command. The baseline acts as a fixed offset.
    rng = torch.Generator().manual_seed(1352)
    labels = [torch.randint(len(x["logits"]), (), generator=rng).item()
              if random_labels else x["target"] for x in data]
    count = [sum(x["sub"] == i for x in data) for i in range(2)]
    w = torch.zeros(128, requires_grad=True, dtype=torch.float64)
    solver = torch.optim.LBFGS([w], max_iter=160, line_search_fn="strong_wolfe")
    logits = torch.nn.utils.rnn.pad_sequence([x["logits"] for x in data], True, -1e9)
    features = torch.nn.utils.rnn.pad_sequence([x["features"] for x in data], True)
    weights = torch.tensor([.5/count[x["sub"]] for x in data], dtype=w.dtype)
    y = torch.tensor(labels)

    def closure():
        solver.zero_grad()
        losses = F.cross_entropy(logits + features @ w, y, reduction="none")
        loss = weights @ losses + .001 * w.square().sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(w.grad).all()
        return loss

    solver.step(closure)
    closure()
    assert w.grad.norm() < .001
    return w.detach()


def summary(rows):
    grouped = [[r for r in rows if r["sub"] == j] for j in range(2)]
    sets = [{r["seed"] for r in group} for group in grouped]
    assert all(len(s) == len(g) >= 18 for s, g in zip(sets, grouped))
    result = dict(n=list(map(len, sets)), both=len(sets[0] & sets[1]),
                  neither=36-len(sets[0] | sets[1]), parity=max(x["error"] for x in rows))
    for k in ("champion", "world", "action", "null"):
        hits = [{r["seed"] for r in g if r[k] == r["target"]} for g in grouped]
        rates = [len(h)/len(s) for h, s in zip(hits, sets)]
        result[k] = dict(hits=list(map(len, hits)), rates=rates, balanced=sum(rates)/2,
                         joint=len(hits[0] & hits[1]))
    result["passed"] = (min(result["action"]["rates"]) >= .8 and
                        result["action"]["balanced"] >= .1 + max(result[k]["balanced"]
                                                                  for k in ("world", "null")))
    return result


def main():
    torch.set_num_threads(1)
    cert = json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())
    ck = Path(cert["checkpoint"])
    assert cert["arm_ok"] and digest(ck) == cert["checkpoint_sha256"]
    model = policy(ck)
    train = collect(model, "arb1347", 1392001)
    weights = {k: fit(train, k == "null") for k in ("action", "null")}
    test = collect(model, "arb1352", 1449001)
    assert not {x["seed"] for x in train} & {x["seed"] for x in test}
    ref = list(map(json.loads, OUT.with_name("arb1352_basis.jsonl").read_text().splitlines()))
    results, records = {}, []
    for split, data in (("train", train), ("test", test)):
        rows = []
        for x, old in zip(data, [r for r in ref if r["split"] == split], strict=True):
            assert all(x[k] == old[k] for k in ("seed", "turn", "sub", "target"))
            z, c = x.pop("logits"), x.pop("features")
            assert z.argmax().item() == old["champion"]
            picks = {k: int((z + c @ w).argmax()) for k, w in weights.items()}
            rows.append(dict(x, **picks, split=split, world=old["learned"], champion=old["champion"]))
        records.extend(rows)
        results[split] = summary(rows)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
