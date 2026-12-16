"""Post-hoc memory resynchronization control for arb1337_recurrence.py."""
import json
from pathlib import Path

import numpy as np
import torch

from arb1337_recurrence import digest, policy, replay, _native_trace_batches


def test_cut(net, seed):
    root = Path(f"/dev/shm/arb1333/base_{seed}")
    decisions = [x for x in map(json.loads, (root / "choices.jsonl").read_text().splitlines())
                 if x["turn"] <= 23]
    rows = _native_trace_batches(root / "g.fct1", len(decisions))
    turns = np.array([x["turn"] for x in decisions])
    assert np.array_equal(np.unique(turns), np.arange(24))
    boundary = np.flatnonzero(turns == 20)
    pre = rows[boundary[0]]["mem_prev"]
    post = rows[boundary[-1]]["mem_prev"]
    if (post - pre).norm() <= .01:
        return dict(seed=seed, eligible=False)
    assert all(any(torch.equal(rows[i]["mem_prev"], m) for m in (pre, post)) for i in boundary)
    omit = {i for i in boundary if torch.equal(rows[i]["mem_prev"], pre)}
    keep = [i for i in range(len(rows)) if i not in omit]
    norms, _, resyncs = replay(net, [rows[i] for i in keep], turns[keep],
                              [decisions[i]["chosen_idx"] for i in keep], False)
    return dict(seed=seed, eligible=True, omitted=len(omit), norms=norms, resyncs=resyncs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    ck = Path(json.loads(Path("runs/arb1335/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
    net = policy(ck)
    for seed in range(1392001, 1392037):
        print(json.dumps(test_cut(net, seed), allow_nan=False), flush=True)
