"""Replay first Tradition fork on native development traces. Run with PYTHONPATH=scripts:src."""
import json
from pathlib import Path

import torch

from arb1325_opening import ACTION, CHAMPION, WORLD, digest, policy, score
from fc_depth_expansion import _native_trace_batches


@torch.no_grad()
def probe(net, path, *, training_row=False):
    audit = json.loads((path / "audit.json").read_text())
    assert audit["totals"]["unhandled_events"] == audit["totals"]["orders_cp_leak"] == 0
    with (path / "choices.jsonl").open() as f:
        i, x = next((i, x) for i, x in enumerate(map(json.loads, f))
                    if x["sub_id"] == 6 and {"POLICY_OLIGARCHY", "POLICY_ARISTOCRACY"}
                    <= {c["tag"] for c in x["candidates"]})
    tags = [c["tag"] for c in x["candidates"]]
    a, b = tags.index("POLICY_ARISTOCRACY"), tags.index("POLICY_OLIGARCHY")
    assert a == x["chosen_idx"] and x["origin"] == "neural"
    lines = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
             if s.startswith("[fc_scores]")]
    assert list(map(int, lines[i][:5])) == [x["turn"], 0, 6, x["actor_id"], len(tags)]
    ref = torch.tensor(list(map(float.fromhex, lines[i][5:])))
    row = _native_trace_batches(path / "g.fct1", i + 1)[i]
    assert row["sub_id"].item() == 6
    plans = torch.cat([row["plan_probs"], torch.eye(row["plan_probs"].shape[-1])])
    inputs = {k: row[k].expand(len(plans), *row[k].shape[1:]) for k in set(WORLD + ACTION)}
    h, _, used = net.encode_world(*(inputs[k] for k in WORLD), map_w=row["map_w"],
                                  use_sdpa=False, plan_probs_override=plans)
    assert torch.equal(used, plans)
    logits = score(net, dict(inputs, h=h, map_w=row["map_w"]))
    error = (logits[0] - ref).abs().max().item()
    assert error < 5e-5 and logits[0].argmax() == ref.argmax() == a
    if training_row:
        return row, (a, b), error
    diffs = {k: (row[k][0, a] != row[k][0, b]).flatten().nonzero().flatten().tolist()
             for k in ACTION if k.startswith("cand_")}
    margin = logits[:, b] - logits[:, a]
    return dict(turn=x["turn"], error=error, differences=diffs, parent_margin=margin[0].item(),
                best_margin=margin[1:].max().item(), reached=(logits[1:].argmax(1) == b).tolist())


def main():
    ck = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == CHAMPION
    net = policy(ck)
    rows = {s: probe(net, Path(f"/dev/shm/arb1309/base_{s}")) for s in range(1392001, 1392037)}
    reach = torch.tensor([r["reached"] for r in rows.values()])
    union = int(reach.any(1).sum())
    shared = reach.sum(0).tolist()
    return dict(union=union, shared=shared, passed=union >= 30 and max(shared) >= 24,
                max_error=max(r["error"] for r in rows.values()),
                collisions=sum(not any(r["differences"].values()) for r in rows.values()), rows=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(main(), indent=2))
