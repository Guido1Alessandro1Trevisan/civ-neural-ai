"""H560. Stress the H559 readout on menus without its target, with no tag gate."""
import json
from pathlib import Path

import torch

from arb1353_readout import OUT, collect, digest, evaluate, fit, policy
from fc_depth_expansion import _native_trace_batches


def hinge(data):
    w = torch.zeros(128, requires_grad=True)
    opt = torch.optim.Adam([w], lr=.025)
    count = [sum(x["sub"] == s for x in data) for s in range(2)]
    for _ in range(8):
        opt.zero_grad()
        for x in data:
            j = x["target"]
            z = x["logits"].float() + x["features"].float() @ w
            if len(z) > 1:
                rival = torch.cat([z[:j], z[j+1:]]).max()
                (torch.relu(.75 + rival - z[j])/count[x["sub"]]).backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
    return w.detach()


@torch.no_grad()
def sweep(net, w, other, seed, old):
    path = Path(f"/dev/shm/arb1352/base_{seed}")
    audit = json.loads((path / "audit.json").read_text())
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    choices = list(map(json.loads, (path / "choices.jsonl").read_text().splitlines()))
    scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
              if s.startswith("[fc_scores]")]
    assert len(choices) == len(scores)
    targets = ("TECH_WRITING", "BUILDING_LIBRARY")
    indices = []
    for i, x in enumerate(choices):
        sub = x["sub_id"]
        if sub in (0, 1) and (14, 25)[sub] <= x["turn"] <= (30, 51)[sub]:
            indices.append(i)
    batches = _native_trace_batches(path / "g.fct1", max(indices)+1)
    seen = set()
    for i in indices:
        row, x, line = batches[i], choices[i], scores[i]
        sub = x["sub_id"]
        tags = [a["tag"] for a in x["candidates"]]
        assert x["origin"] == "neural" and row["sub_id"].item() == sub and row["cand_mask"].all()
        assert list(map(int, line[:5])) == [x["turn"], 0, sub, x["actor_id"], len(tags)]
        captured = []
        handle = net.logit_hid.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
        try:
            z = evaluate(net, row, row["plan_probs"])[0]
        finally:
            handle.remove()
        c, = captured
        error = (z - torch.tensor(list(map(float.fromhex, line[5:])))).abs().max().item()
        assert error < 5e-5 and int(z.argmax()) == x["chosen_idx"]
        action = int((z.double() + c[0].double() @ w).argmax())
        adam = int((z + c[0] @ other).argmax())
        # Labels are read only after the predictions have been computed.
        present = targets[sub] in tags
        goal = tags.index(targets[sub]) if present else x["chosen_idx"]
        first = present and sub not in seen
        if first:
            seen.add(sub)
            r = old[seed, sub]
            assert (goal, action, x["turn"]) == (r["target"], r["action"], r["turn"])
        if first or x["turn"] <= 44:
            yield dict(seed=seed, turn=x["turn"], sub=sub, present=present, first=first,
                       correct=action == goal, adam=adam == goal, error=error)


def report(rows):
    result = dict(parity=max(x["error"] for x in rows), passed=True)
    for sub, name in enumerate(("research", "production")):
        items = [x for x in rows if x["sub"] == sub]
        first = [x for x in items if x["first"]]
        assert len(first) == (35, 23)[sub]
        counts = result[name] = dict(adam_first=[sum(x["adam"] for x in first), len(first)])
        result["passed"] &= counts["adam_first"][0] >= .8*len(first)
        for flag, key, bar in ((True, "selected", .8), (False, "retained", .95)):
            group = [x for x in items if x["present"] == flag and x["turn"] <= 44]
            hits = sum(x["correct"] for x in group)
            counts[key] = [hits, len(group)]
            counts[key+"_starts"] = len({x["seed"] for x in group})
            result["passed"] &= len(group) >= 18 and hits >= bar*len(group)
    return result


def main():
    torch.set_num_threads(1)
    cert = json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())
    ck = Path(cert["checkpoint"])
    assert cert["arm_ok"] and digest(ck) == cert["checkpoint_sha256"]
    model = policy(ck)
    train = collect(model, "arb1347", 1392001)
    w, other = fit(train, False), hinge(train)
    old = {(x["seed"], x["sub"]): x for x in map(json.loads, OUT.read_text().splitlines())
           if x["split"] == "test"}
    rows = [r for s in range(1449001, 1449037) for r in sweep(model, w, other, s, old)]
    result = report(rows)
    Path("runs/arb1353/menus.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
