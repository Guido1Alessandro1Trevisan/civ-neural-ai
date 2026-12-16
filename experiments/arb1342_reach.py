"""Enumerate frozen PLAN categories on the H533 military operation forks."""
import json
from pathlib import Path

import torch

from arb1325_opening import ACTION, CHAMPION, WORLD, digest, policy, score
from fc_depth_expansion import _native_trace_batches


@torch.no_grad()
def probe(net, seed, turn):
    path = Path(f"/dev/shm/arb1333/base_{seed}")
    choices = list(map(json.loads, (path / "choices.jsonl").read_text().splitlines()))
    (i, x), = [(i, x) for i, x in enumerate(choices) if x["sub_id"] == 10 and x["turn"] == turn]
    tags = [c["tag"] for c in x["candidates"]]
    a = x["chosen_idx"]
    b, = [j for j, c in enumerate(x["candidates"]) if c["tag"] == "OP_DEFEND_CITY" and c["feat"][9] == 1]
    assert a != b and tags[a] == tags[b] and x["origin"] == "neural"
    lines = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
             if s.startswith("[fc_scores]")]
    assert list(map(int, lines[i][:5])) == [x["turn"], 0, 10, x["actor_id"], len(tags)]
    ref = torch.tensor(list(map(float.fromhex, lines[i][5:])))
    row = _native_trace_batches(path / "g.fct1", i + 1)[i]
    assert row["sub_id"].item() == 10
    # Culture was disabled in these 24-feature traces. Check the d32 extension is inert.
    assert row["world_feat"].size(-1) == 24 and net.world_in_fc1.in_features == 32
    assert not net.world_in_fc1.weight[:, 24:].any()
    row["world_feat"] = torch.nn.functional.pad(row["world_feat"], (0, 8))
    plans = torch.cat([row["plan_probs"], torch.eye(row["plan_probs"].shape[-1])])
    inputs = {k: row[k].expand(len(plans), *row[k].shape[1:]) for k in set(WORLD + ACTION)}
    h, _, used = net.encode_world(*(inputs[k] for k in WORLD), map_w=row["map_w"],
                                  use_sdpa=False, plan_probs_override=plans)
    assert torch.equal(used, plans)
    logits = score(net, dict(inputs, h=h, map_w=row["map_w"]))
    error = (logits[0] - ref).abs().max().item()
    assert error < 5e-5 and logits[0].argmax() == ref.argmax() == a
    assert len(plans) == 11
    return dict(error=error, reached=(logits[1:].argmax(1) == b).tolist())


def main():
    ck = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == CHAMPION
    net = policy(ck)
    path = Path(__file__).with_name("arb1342_target.jsonl")
    rows = {r["seed"]: probe(net, r["seed"], r["turn"])
            for r in map(json.loads, path.read_text().splitlines()) if r["turn"] is not None}
    assert len(rows) == 7
    reached = [s for s, x in rows.items() if any(x["reached"])]
    return dict(rows=rows, reached=reached, max_error=max(x["error"] for x in rows.values()),
                passed={1392004, 1392021, 1392025}.issubset(reached))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(main(), indent=2))
