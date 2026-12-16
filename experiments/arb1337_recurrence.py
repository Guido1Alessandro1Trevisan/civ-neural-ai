"""Measure temporal gradients on H508 openings with the production unroll.

Run at the repo root with PYTHONPATH=scripts:src and the native H508 traces.
Detach only the recurrent return, preserving the same-turn actor path.
"""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import fc_real_bnw_rl as rl
from contextlib import nullcontext
from arb1325_opening import WORLD, digest, policy, score
from fc_depth_expansion import _native_trace_batches


def replay(net, rows, turns, labels, detach):
    chunks = rl.build_recurrent_turn_chunks(np.zeros_like(turns), turns, np.arange(len(turns)),
                                           bptt_len=8, burn_in=4)
    assert chunks["valid_mask"][2].all()
    width = max(x["world_feat"].size(1) for x in rows)
    assert width == 64
    def cat(k):
        return torch.cat([x[k] for x in rows])
    world = cat("world_feat").requires_grad_()
    original = net.encode_world

    def encode(*args, **kw):
        h, m, p = original(*args, **kw)
        return h, m.detach() if detach else m, p

    with patch.object(net, "encode_world", encode):
        out = rl.unroll_bptt_chunk_minibatch(
            net, chunks, np.array([2]), wf=world, wt=cat("world_type"),
            wm=cat("world_mask"), wqr=cat("world_hex_qr"), wrel_p=cat("world_rel"),
            mp=cat("mem_prev"), plan_probs_override_t=cat("plan_probs"),
            map_w=rows[0]["map_w"], dev=torch.device("cpu"), use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=lambda rel: rel, autocast_ctx_fn=lambda *_: nullcontext())
    idx = out["idx"].tolist()
    assert sorted(idx) == np.flatnonzero(turns >= chunks["turn_numbers"][2, 4]).tolist()
    logits, losses = [], []
    for j, i in enumerate(idx):
        if turns[i] == turns[-1]:
            x = score(net, dict(rows[i], h=out["H_w"][j:j+1]))
            logits.append(x.detach().flatten())
            if x.size(1) > 1:
                losses.append(F.cross_entropy(x, torch.tensor([labels[i]])))
    assert losses
    grad, = torch.autograd.grad(torch.stack(losses).mean(), world)
    assert torch.isfinite(grad).all()
    assert not grad[turns < chunks["turn_numbers"][2, 4]].any()
    norms = [grad[turns == t].norm().item() for t in chunks["turn_numbers"][2, 4:][::-1]]
    return norms, torch.cat(logits), out["mem_gap_resync_cnt"]


def audit(net, seed):
    root = Path(f"/dev/shm/arb1333/base_{seed}")
    totals = json.loads((root / "audit.json").read_text())["totals"]
    assert totals["orders_cp_leak"] == totals["unhandled_events"] == 0
    decisions = list(map(json.loads, (root / "choices.jsonl").read_text().splitlines()))
    turns = np.array([x["turn"] for x in decisions])
    end = np.unique(turns)[23]
    n = int((turns <= end).sum())
    turns = turns[:n]
    assert np.all(np.diff(turns) >= 0)
    rows = _native_trace_batches(root / "g.fct1", n)
    lines = [s.split()[1:] for s in (root / "game.log").read_text().splitlines()
             if s.startswith("[fc_scores]")]
    assert len(lines) == len(decisions) and len(rows) == n
    labels = [x["chosen_idx"] for x in decisions[:n]]
    errors = []
    for i, row in enumerate(rows):
        x = decisions[i]
        assert x["origin"] == "neural" and row["sub_id"].item() == x["sub_id"]
        assert list(map(int, lines[i][:5])) == [x["turn"], 0, x["sub_id"], x["actor_id"], len(x["candidates"])]
        if turns[i] == end:
            ref = torch.tensor(list(map(float.fromhex, lines[i][5:])))
            h, _, _ = net.encode_world(*(row[k] for k in WORLD), map_w=row["map_w"],
                                        plan_probs_override=row["plan_probs"], use_sdpa=False)
            logits = score(net, dict(row, h=h))[0]
            errors.append((logits - ref).abs().max().item())
            assert logits.argmax() == ref.argmax() == labels[i] and errors[-1] < 5e-5
    norms, lp, resets = replay(net, rows, turns, labels, False)
    null, other, count = replay(net, rows, turns, labels, True)
    assert torch.equal(lp, other) and count == resets and max(null[1:]) == 0
    times = np.unique(turns)[-8:]
    return dict(seed=seed, turns=times.tolist(), norms=norms, detached=null, resyncs=resets,
                error=max(errors), decisions=int((turns >= times[0]).sum()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    ck = Path(json.loads(Path("runs/arb1335/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
    model = policy(ck)
    for s in range(1392001, 1392037):
        print(json.dumps(audit(model, s), allow_nan=False), flush=True)
