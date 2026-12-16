"""Distill three successive Liberty choices into one native search-free policy.

Use PYTHONPATH=scripts:src. Run with --fit on the controller, then run with
--check after nine unscripted smoke games. No rewards or win labels are used.
"""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from arb1325_opening import CHAMPION, WORLD, digest, export_cvfc_binary, pack, policy, score
from arb1329_recovery import read
from fc_depth_expansion import _native_trace_batches

OUT = Path("runs/arb1331")
ROOT = Path("/dev/shm/arb1331")
TAGS = ["POLICY_BRANCH_LIBERTY", "POLICY_REPUBLIC", "POLICY_COLLECTIVE_RULE"]
TRAIN = range(1392001, 1392007)
SMOKE = range(1392007, 1392016)


def actions(folder):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert audit["seat"] == 0
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (folder / "game.log").read_text()
    return read(folder / "choices.jsonl")


def chosen(x):
    return x["candidates"][x["chosen_idx"]]["tag"]


@torch.no_grad()
def example(net, path, decisions, i):
    """Align the native scorer index after removing all previous overrides."""
    x = decisions[i]
    assert x["sub_id"] == 6 and x["origin"] == "neural"
    j = sum(z["origin"] == "neural" for z in decisions[:i])
    scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
              if s.startswith("[fc_scores]")]
    assert len(scores) == sum(z["origin"] == "neural" for z in decisions)
    line = scores[j]
    assert list(map(int, line[:5])) == [x["turn"], 0, 6, x["actor_id"], len(x["candidates"])]
    b = _native_trace_batches(path / "g.fct1", j + 1)[j]
    assert b["sub_id"].item() == 6
    b["h"], _, used = net.encode_world(*(b[k] for k in WORLD), map_w=b["map_w"],
                                       use_sdpa=False, plan_probs_override=b["plan_probs"])
    assert torch.equal(used, b["plan_probs"])
    ref = torch.tensor(list(map(float.fromhex, line[5:])))
    logits = score(net, b)[0]
    assert logits.shape == ref.shape
    error = (ref - logits).abs().max().item()
    assert error < 5e-5 and logits.argmax() == ref.argmax() == x["chosen_idx"]
    return dict(b, ref=ref, opening=True, error=error)


def collect(net):
    for seed in TRAIN:
        teacher = actions(ROOT / f"liberty_{seed}")
        indices = [i for i, x in enumerate(teacher) if x["sub_id"] == 6]
        for k, tag in enumerate(TAGS):
            i = indices[k]
            assert chosen(teacher[i]) == tag and teacher[i]["origin"] == "replay_script"
            path = ROOT / f"fork{k}_{seed}" if k else Path(f"/dev/shm/arb1309/base_{seed}")
            trace = actions(path)
            assert teacher[:i] == trace[:i]
            assert all(teacher[i][key] == trace[i][key] for key in
                       ("turn", "seat", "sub_id", "actor_id", "state_summary", "candidates"))
            yield dict(example(net, path, trace, i), target=teacher[i]["chosen_idx"])


def fit(net, batch, null):
    params = [net.sub_film_beta.weight, net.sub_film_gamma.weight]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=.035)
    y = batch["target"]
    if null:
        rng = torch.Generator().manual_seed(1331)
        y = torch.multinomial(batch["cand_mask"].float(), 1, generator=rng).flatten()
    for _ in range(80):
        opt.zero_grad()
        loss = F.cross_entropy(score(net, batch), y)
        assert torch.isfinite(loss)
        loss.backward()
        for p in params:
            assert torch.isfinite(p.grad).all() and not p.grad[:6].any() and not p.grad[7:].any()
        opt.step()
    return net.requires_grad_(False)


def train():
    ck = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(ck) == CHAMPION
    parent = policy(ck)
    rows = list(collect(parent))
    batch = pack(rows)
    assert (score(parent, batch) - batch["ref"]).abs().max() < 5e-5
    trained = fit(policy(ck), batch, False)
    null = fit(policy(ck), batch, True)
    dest = OUT / "liberty.cvfc"
    export_cvfc_binary(trained, dest)
    loaded = policy(dest)
    for (name, x), (other, y) in zip(parent.iter_inference_tensors(), loaded.iter_inference_tensors(), strict=True):
        assert name == other
        if name in ("sub_film_beta.weight", "sub_film_gamma.weight"):
            assert torch.equal(x[:6], y[:6]) and torch.equal(x[7:], y[7:])
        else:
            assert torch.equal(x, y)
    assert torch.equal(score(trained, batch), score(loaded, batch))
    result = dict(max_error=max(x["error"] for x in rows), sha256=digest(dest))
    for name, model in (("parent", parent), ("student", loaded), ("null", null)):
        ok = (score(model, batch).argmax(1) == batch["target"]).reshape(len(TRAIN), len(TAGS))
        result[name] = dict(each=ok.sum(0).tolist(), sequences=int(ok.all(1).sum()))
    return result


def check():
    trained = json.loads((OUT / "fit.json").read_text())
    assert digest(OUT / "liberty.cvfc") == trained["sha256"]
    student = policy(OUT / "liberty.cvfc")
    rows = []
    for seed in SMOKE:
        path = ROOT / f"student_{seed}"
        ref = ROOT / f"liberty_{seed}"
        teacher, trace = actions(ref), actions(path)
        for p in (ref, path):
            assert json.loads((p / "audit.json").read_text())["final_turn"] == 51
        assert all(x["origin"] == "neural" for x in trace)
        ids = [i for i, x in enumerate(trace) if x["sub_id"] == 6]
        errors = [example(student, path, trace, i)["error"] for i in ids]
        tags = [chosen(trace[i]) for i in ids]
        def commands(log):
            return [(x["turn"], x["seat"], x["sub_id"], x["actor_id"],
                     x["candidates"][x["chosen_idx"]]) for x in log]
        same = commands(trace) == commands(teacher)
        summary = (ref / "summary.csv").read_bytes() == (path / "summary.csv").read_bytes()
        rows.append(dict(seed=seed, tags=tags, sequence=tags[:3] == TAGS, same_commands=same,
                         same_summary=summary, max_error=max(errors)))
    n = sum(r["sequence"] for r in rows)
    exact = sum(r["same_summary"] and r["same_commands"] for r in rows)
    return dict(sequences=n, exact=exact, max_error=max(r["max_error"] for r in rows), rows=rows,
                passed=n >= 8 and exact >= 7 and trained["student"]["sequences"] > trained["null"]["sequences"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps({"--fit": train, "--check": check}[sys.argv[1]](), indent=2))
