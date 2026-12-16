"""H523. Can decision-only FP32 traces recover the actor's PLAN recurrence?

PYTHONPATH=scripts:src. This probes the selector conditional on recorded GRU
states. It never fills gaps with inferred policy actions or trains a learner.
Matching a numerical transition is necessary but cannot prove its provenance.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from arb1325_opening import CHAMPION, WORLD, digest, policy, score
from arb1329_recovery import SEEDS, read
from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream
from fc_depth_expansion import _native_trace_batches

DATA = Path(__file__).with_suffix(".jsonl")
TOL = 1e-6


def selector():
    ck = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == CHAMPION
    net = policy(ck)
    # Culture observations were off in H508. Only permit zero-extension
    # when the missing input columns have identically zero projection.
    assert net.world_in_fc1.in_features == 32 and not net.world_in_fc1.weight[:, 24:].any()
    net.plan_fc1.requires_grad_(True)
    net.plan_fc2.requires_grad_(True)
    return net


def blend(prev, fresh):
    mixed = .85 * prev + .15 * fresh
    return mixed / mixed.sum(-1, keepdim=True)


def classify(fresh, actual):
    """Compare one transition at a time, using the *recorded* prior."""
    pred = torch.stack([fresh[1:], actual[:-1], blend(actual[:-1], fresh[1:])])
    matches = (pred - actual[1:]).abs().amax(2) <= TOL
    labels = np.array(["fresh", "hold", "ema"], dtype=object)[matches.int().argmax(0).numpy()]
    labels[matches.sum(0).numpy() == 0] = "missing"
    labels[matches.sum(0).numpy() > 1] = "ambiguous"
    first = "fresh" if (actual[0] - fresh[0]).abs().max() <= TOL else "missing"
    return [first, *labels.tolist()]


def reconstruct(modes, fresh):
    # After a gap, only an unambiguous fresh transition restarts the graph.
    p = None
    for mode, q in zip(modes, fresh, strict=True):
        if mode == "fresh":
            p = q
        elif mode == "ema" and p is not None:
            p = blend(p, q)
        elif mode != "hold":
            p = None
        yield p


def probe(net, batch, plan, ref, chosen):
    net.zero_grad(set_to_none=True)
    h, _, used = net.encode_world(*(batch[k] for k in WORLD), map_w=batch["map_w"],
                                   plan_probs_override=plan[None], use_sdpa=False)
    assert torch.equal(used[0], plan)
    logits = score(net, dict(batch, h=h))[0]
    assert logits.shape == ref.shape and torch.isfinite(logits).all()
    loss = -F.log_softmax(logits, 0)[chosen]
    loss.backward()
    grad = torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad and p.grad is not None])
    assert torch.isfinite(grad).all()
    return dict(error=float((logits.detach()-ref).abs().max()), norm=grad.norm().item(),
                match=logits.argmax().item() == chosen)


def opening(seed, net):
    path = Path(f"/dev/shm/arb1333/base_{seed}")
    audit = json.loads((path / "audit.json").read_text())
    assert audit["final_turn"] == 51 and audit["seat"] == 0
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    stream = read_cpp_fct1_stream((path/"g.fct1").read_bytes(), allow_truncated=False)
    assert stream.header.feat_dtype == 0 and stream.header.d_w == 24
    worlds = [w for w in stream.worlds if w.turn <= 50]
    assert worlds and all(w.turn > 50 for w in stream.worlds[len(worlds):])
    assert all(w.seat == 0 and w.has_mem_plan and 0 <= w.turn <= 50 for w in worlds)
    epochs = np.array([w.world_epoch_id for w in worlds])
    assert np.all(np.diff(epochs) > 0)
    emp = torch.from_numpy(np.stack([w.feat[0] for w in worlds]))
    mem = torch.from_numpy(np.stack([w.mem for w in worlds]))
    actual = torch.from_numpy(np.stack([w.plan_probs for w in worlds]))
    x = net.world_in_fc2(F.silu(net.world_in_fc1(F.pad(emp, (0, 8)))))
    fresh = net.plan_fc2(F.silu(net.plan_fc1(torch.cat([x, mem], 1)))).softmax(-1)
    assert torch.isfinite(actual).all() and torch.isfinite(fresh).all()
    modes = classify(fresh.detach(), actual)
    plans = list(reconstruct(modes, fresh))
    comparable = [i for i, p in enumerate(plans) if p is not None]
    gaps = [i for i, k in enumerate(modes) if k == "missing"]
    result = dict(seed=seed, worlds=len(worlds), modes=Counter(modes), recovered=len(comparable),
                  missing_after_skip=sum(int(i > 0 and epochs[i]-epochs[i-1] > 1) for i in gaps),
                  first_missing=[worlds[gaps[0]].turn, int(epochs[gaps[0]])] if gaps else None,
                  fresh_errors=int(((actual-fresh.detach()).abs().amax(1) > TOL).sum()),
                  worst=max((float((plans[i].detach()-actual[i]).abs().max()) for i in comparable), default=None))
    choices = read(path / "choices.jsonl")
    lines = [s.split()[1:] for s in (path/"game.log").read_text().splitlines() if s.startswith("[fc_scores]")]
    assert len(choices) == len(lines) == len(stream.decisions)
    assert all(r["origin"] == "neural" for r in choices)
    idx = next((i for i, r in enumerate(choices) if 20 <= r["turn"] <= 50 and r["sub_id"] == 1
                and len(r["candidates"]) > 1), None)
    if idx is None:
        return result
    dec, row, line = stream.decisions[idx], choices[idx], lines[idx]
    assert list(map(int, line[:5])) == [dec.turn, 0, 1, row["actor_id"], dec.num_cands]
    assert row["turn"] == dec.turn and row["chosen_idx"] == dec.chosen_idx and dec.sub_id == 1
    j = stream.world_index_by_seat_epoch[0, dec.world_epoch_id]
    batch = _native_trace_batches(path / "g.fct1", idx+1)[idx]
    batch["world_feat"] = F.pad(batch["world_feat"], (0, 8))
    ref = torch.tensor(list(map(float.fromhex, line[5:])))
    result["turn"] = dec.turn
    result["stored"] = probe(net, batch, actual[j], ref, dec.chosen_idx)
    if plans[j] is not None:
        result["replay"] = probe(net, batch, plans[j], ref, dec.chosen_idx)
    with torch.no_grad():
        h, _, _ = net.encode_world(*(batch[k] for k in WORLD), map_w=batch["map_w"],
                                   plan_probs_override=fresh[j:j+1], use_sdpa=False)
        result["naive_error"] = (score(net, dict(batch, h=h))[0] - ref).abs().max().item()
    return result


def summary(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected 36 complete traces")
    counts = sum((Counter(r["modes"]) for r in rows), Counter())
    assert set(counts) <= {"fresh", "hold", "ema", "ambiguous", "missing"}
    assert sum(counts.values()) == sum(r["worlds"] for r in rows)
    out = dict(modes=counts, worlds=sum(counts.values()), fresh_errors=sum(r["fresh_errors"] for r in rows),
               gaps_after_skip=sum(r["missing_after_skip"] for r in rows),
               recovered=sum(r["recovered"] for r in rows),
               complete=sum(r["recovered"] == r["worlds"] and r["worst"] <= TOL for r in rows),
               naive_failures=sum(r.get("naive_error", 0) >= 5e-5 for r in rows))
    for k in ("stored", "replay"):
        vals = [r[k] for r in rows if k in r]
        out[k] = dict(probes=len(vals), nonzero=sum(v["norm"] > 0 for v in vals),
                      failures=sum(v["error"] >= 5e-5 or not v["match"] for v in vals),
                      worst=max((v["error"] for v in vals), default=None))
    out["passed"] = (out["complete"] == 36 and out["replay"]["nonzero"] >= 30
                     and not out["stored"]["failures"] and not out["replay"]["failures"])
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    net = selector()
    rows = [opening(s, net) for s in SEEDS]
    result = summary(rows)
    DATA.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    print(json.dumps(result, indent=2))
