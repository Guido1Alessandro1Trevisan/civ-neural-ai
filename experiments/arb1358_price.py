"""H573. Score hypothetical asking prices on archived Deity menus.

Run with PYTHONPATH=scripts:src and the H556 control traces. A price
comparison says nothing about a rival's ability or willingness to pay.
"""
import json
from math import comb
from pathlib import Path

import torch

from arb1325_opening import digest, policy
from arb1352_basis import evaluate
from arb1352_library import ROOT, SEEDS, inspect, read
from fc_depth_expansion import _native_trace_batches


def quotes(row, j, prices):
    # Preserve the original identity, pointer, relative position and context.
    out = dict(row)
    for k, v in row.items():
        if k.startswith("cand_"):
            out[k] = torch.cat((v[:, :j+1], v[:, j:]), dim=1)
    out["cand_feat"][0, j:j+2, 0] = torch.tensor([.55 + .05 * g for g in prices])
    return out


@torch.no_grad()
def replay(net, game):
    seed = game["seed"]
    folder = ROOT / f"base_{seed}"
    choices, *_ = inspect(folder, game, False)
    sales = [(i, x) for i, x in enumerate(choices)
             if x["sub_id"] == 12 and x["turn"] <= 50
             and any(c["tag"] == "diplo_lux_sell" for c in x["candidates"])]
    if not sales:
        return dict(seed=seed, menus=0)
    i, x = sales[0]
    tags = [c["tag"] for c in x["candidates"]]
    assert tags.count("diplo_lux_sell") == 1
    j = tags.index("diplo_lux_sell")
    row = _native_trace_batches(folder / "g.fct1", i+1)[i]
    scores = [s.split()[1:] for s in (folder / "game.log").read_text().splitlines()
              if s.startswith("[fc_scores]")]
    assert len(scores) == len(choices)
    assert list(map(int, scores[i][:5])) == [x["turn"], 0, 12, x["actor_id"], len(tags)]
    assert torch.allclose(row["cand_feat"][0, j, 1:6], torch.tensor([.05, .2, 1., .4, 0.]))
    ref = torch.tensor(list(map(float.fromhex, scores[i][5:])))
    base = evaluate(net, row, row["plan_probs"])[0]
    error = (ref - base).abs().max().item()
    assert error < 5e-5 and base.argmax() == ref.argmax() == x["chosen_idx"]
    plans = torch.cat((row["plan_probs"], torch.eye(10)))
    results = []
    for prices in ((3, 7), (7, 3)):
        logits = evaluate(net, quotes(row, j, prices), plans)
        assert torch.isfinite(logits).all()
        margin = logits[:, j+prices.index(7)] - logits[:, j+prices.index(3)]
        picks = [prices[k-j] if j <= k <= j+1 else 0 for k in logits.argmax(1).tolist()]
        results.append(dict(margin=margin.tolist(), picks=picks))
    return dict(seed=seed, menus=len(sales), turn=x["turn"], error=error,
                original_sale=x["chosen_idx"] == j, orders=results)


def summarize(rows):
    assert [x["seed"] for x in rows] == list(SEEDS)
    covered = [x for x in rows if x["menus"]]
    n = len(covered)
    high = [sum(all(o["margin"][i] > 0 for o in x["orders"]) for x in covered)
            for i in range(11)]
    p = sum(comb(n, k) for k in range(high[0], n+1)) / (2**n)
    return dict(starts=len(rows), covered=n, menus=sum(x["menus"] for x in rows),
                max_error=max((x["error"] for x in covered), default=None),
                higher_in_both=high, uniform_expected=n/2, p_upper=p,
                original_sales=sum(x["original_sale"] for x in covered),
                incumbent_choices=[{g: sum(x["orders"][i]["picks"][0] == g for x in covered)
                                    for g in (0, 3, 7)} for i in range(2)],
                passed=n >= 12 and min(high)*4 >= 3*n and p < .05)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep verification enabled")
    torch.set_num_threads(1)
    ck = Path(json.loads(Path("runs/arb1349/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
    model = policy(ck)
    path, = Path("runs/arb1349").glob("screen_*/eval_games.jsonl")
    games = sorted(read(path), key=lambda g: g["seed"])
    assert [g["seed"] for g in games] == list(SEEDS)
    rows = [replay(model, g) for g in games]
    Path("runs/arb1358/prices.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(summarize(rows), indent=2))
