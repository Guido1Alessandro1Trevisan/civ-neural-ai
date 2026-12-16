"""H565. Replay first peaceful diplomacy menus with a hypothetical offer.

Run with PYTHONPATH=scripts:src. These are counterfactual logits, not legal
action traces from a rebuilt game. In particular, UI cooldowns are unobserved.
"""
from collections import Counter
import json
from pathlib import Path

import torch

from arb1325_opening import digest, policy
from arb1352_basis import evaluate
from fc_depth_expansion import _native_trace_batches

SEEDS = range(1449001, 1449037)
TAG = "diplo_propose_dof"
PREFIX = (.85, .05, .50, .90, .70, 0.)


def proposal(row):
    """Use WAIT's rival pointer, geometry and shared rival features."""
    assert row["sub_id"].item() == 12 and row["cand_verb"][0, 0] == 48
    extra = {k: v[:, :1].clone() for k, v in row.items() if k.startswith("cand_")}
    extra["cand_feat"][0, 0, :6] = torch.tensor(PREFIX)
    extra["cand_verb"].fill_(51)
    return extra


def augment(row):
    return {**row, **{k: torch.cat((row[k], v), dim=1) for k, v in proposal(row).items()}}


@torch.no_grad()
def replay(net, seed):
    folder = Path("/dev/shm/arb1352") / f"base_{seed}"
    audit = json.loads((folder / "audit.json").read_text())
    assert (audit["seat"], audit["final_turn"]) == (0, 51)
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    log = (folder / "game.log").read_text()
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
    scores = [s.split()[1:] for s in log.splitlines() if s.startswith("[fc_scores]")]
    choices = list(map(json.loads, (folder / "choices.jsonl").read_text().splitlines()))
    batches = _native_trace_batches(folder / "g.fct1", len(choices)+1)
    seen, result, checks = set(), [], 0
    for x, line, row in zip(choices, scores, batches, strict=True):
        if x["sub_id"] != 12 or x["candidates"][0]["tag"] != "diplo_wait":
            continue
        actor = x["actor_id"]
        tags = [c["tag"] for c in x["candidates"]]
        assert x["seat"] == 0 and x["origin"] == "neural"
        assert list(map(int, line[:5])) == [x["turn"], 0, 12, actor, len(tags)]
        assert all(c["sub_id"] == actor for c in x["candidates"])
        if TAG in tags:
            j = tags.index(TAG)
            for k, v in proposal(row).items():
                assert torch.equal(row[k][:, j:j+1], v), (seed, k)
            checks += 1
        # Exclude any rival already encountered at war, offered friendship
        # or already in a friendship. Each rival contributes at most once.
        f = row["cand_feat"][0, 0]
        if actor in seen or x["turn"] > 50:
            continue
        if f[6] or f[13] or TAG in tags:
            seen.add(actor)
            continue
        if f[11] or f[12]:
            continue
        seen.add(actor)
        ref = torch.tensor([float.fromhex(v) for v in line[5:]])
        base = evaluate(net, row, row["plan_probs"])[0]
        error = (base-ref).abs().max().item()
        assert error < 5e-5 and ref.argmax() == base.argmax() == x["chosen_idx"]
        plans = torch.cat((row["plan_probs"], torch.eye(10)))
        scores_new = evaluate(net, augment(row), plans)
        assert torch.isfinite(scores_new).all()
        idx = scores_new.argmax(1).tolist()
        result.append(dict(seed=seed, turn=x["turn"], actor=actor, error=error,
                           before=tags[x["chosen_idx"]], after=(tags+[TAG])[idx[0]],
                           asks=[int(i == len(tags)) for i in idx]))
    return result, checks


def summarize(rows):
    pairs = {(x["seed"], x["actor"]) for x in rows}
    assert len(pairs) == len(rows) and all(s in SEEDS for s, _ in pairs)
    assert all(len(x["asks"]) == 11 and all(a in (0, 1) for a in x["asks"]) for x in rows)
    counts = list(map(sum, zip(*(x["asks"] for x in rows))))
    starts = len({s for s, _ in pairs})
    return dict(n=len(rows), starts=starts, asks=counts, before=Counter(x["before"] for x in rows),
                after=Counter(x["after"] for x in rows),
                all_plans=sum(all(x["asks"]) for x in rows),
                max_error=max((x["error"] for x in rows), default=None),
                passed=starts >= 24 and min(counts)*10 >= 9*len(rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep trace checks enabled")
    torch.set_num_threads(1)
    ck = Path(json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
    model = policy(ck)
    data, checks = zip(*(replay(model, s) for s in SEEDS))
    assert sum(checks) > 0
    rows = sum(data, [])
    Path("runs/arb1355/choices.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(dict(summarize(rows), native_proposals=sum(checks)), indent=2))
