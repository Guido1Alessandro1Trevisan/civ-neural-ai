"""One dataset aggregation step for the culture option, with frozen development histories.

Run on the controller with PYTHONPATH=scripts:src. Inputs are native FP32 traces.
No terminal outcomes or features from future turns enter training.
"""
import json
from pathlib import Path

import torch

from arb1325_opening import (CHAMPION, CULTURE, WORLD, digest, export_cvfc_binary,
                            fit, pack, policy, score)
from fc_depth_expansion import _native_trace_batches

ROOT = Path("runs/arb1329")
OLD = Path("runs/arb1325")


@torch.no_grad()
def histories(folder, start, actor, teacher):
    """Check recorded actor logits before relabeling with the fixed champion."""
    rows, errors, edits = [], [], []
    for seed in range(start, start + 36):
        path = Path("/dev/shm") / f"{folder}_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["final_turn"] >= 21
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        choices = list(map(json.loads, (path / "choices.jsonl").read_text().splitlines()))
        overrides = [x for x in choices if x["origin"] != "neural"]
        if folder == "arb1325/culture":
            x, = overrides
            assert x["origin"] == "replay_script" and x["turn"] == 0 and x["sub_id"] == 1
            assert x["candidates"][x["chosen_idx"]]["tag"] in CULTURE
        else:
            assert not overrides
        choices = [x for x in choices if x["origin"] == "neural"]
        scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
                  if s.startswith("[fc_scores]")]
        assert len(scores) == len(choices)
        ids = [i for i, x in enumerate(choices) if x["turn"] <= 20 and
               x["sub_id"] == 1 and len(x["candidates"]) > 1]
        assert sum(choices[i]["turn"] == 0 for i in ids) == 1 - len(overrides)
        if not ids:
            continue
        batches = _native_trace_batches(path / "g.fct1", max(ids) + 1)
        for i in ids:
            x, b, line = choices[i], batches[i], scores[i]
            tags = [c["tag"] for c in x["candidates"]]
            assert list(map(int, line[:5])) == [x["turn"], 0, 1, x["actor_id"], len(tags)]
            assert b["sub_id"].item() == 1
            # Only production FiLM differs. Neither world encoding nor PLAN changes.
            h, _, _ = teacher.encode_world(*(b[k] for k in WORLD), map_w=b["map_w"],
                                           use_sdpa=False, plan_probs_override=b["plan_probs"])
            b["h"] = h
            recorded = torch.tensor(list(map(float.fromhex, line[5:])))
            actual = score(actor, b)[0]
            errors.append(float((actual - recorded).abs().max()))
            assert errors[-1] < 5e-5 and actual.argmax() == recorded.argmax() == x["chosen_idx"]
            opening = x["turn"] == 0
            ref = recorded if actor is teacher else score(teacher, b)[0]
            target = int(ref.argmax())
            if opening:
                assert tags[target] == "UNIT_WORKER"
                target, = [j for j, tag in enumerate(tags) if tag in CULTURE]
            if x["chosen_idx"] != target:
                edits.append([seed, x["turn"], tags[x["chosen_idx"]], tags[target]])
            if opening and actor is not teacher:
                continue  # keep the original T0 labels exactly once
            rows.append(dict(b, ref=ref, target=target, opening=opening,
                             settler=tags[target] == "UNIT_SETTLER", seed=seed, turn=x["turn"]))
    return rows, max(errors), edits


def check_weights(base, other):
    for (k, a), (name, b) in zip(base.iter_inference_tensors(), other.iter_inference_tensors(), strict=True):
        assert k == name
        if k in ("sub_film_beta.weight", "sub_film_gamma.weight"):
            assert torch.equal(a[:1], b[:1]) and torch.equal(a[2:], b[2:])
        else:
            assert torch.equal(a, b), k


@torch.no_grad()
def assess(model, rows):
    batch = pack(rows)
    logits = score(model, batch)
    assert torch.isfinite(logits).all()
    same = logits.argmax(1) == batch["target"]
    early = batch["opening"]
    missed = [r for r, ok in zip(rows, same) if not ok and not r["opening"]]
    return dict(hits=int(same[early].sum()), kept=int(same[~early].sum()),
                later=int((~early).sum()), lost_settlers=sum(r["settler"] for r in missed),
                edited_seeds=len({r["seed"] for r in missed}))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    path = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(path) == CHAMPION
    assert digest(OLD / "culture.cvfc") == json.loads((OLD / "student.json").read_text())["sha256"]
    teacher, prior = policy(path), policy(OLD / "culture.cvfc")
    check_weights(teacher, prior)
    original, e1, _ = histories("arb1309/base", 1392001, teacher, teacher)
    visited, e2, edits = histories("arb1329/student", 1392001, prior, teacher)
    print("Training menus", len(original), len(visited), "corrections", len(edits), flush=True)
    # Same initial checkpoint, optimizer, iterations, opening margin and loss as H492.
    updated = fit(policy(path), pack(original + visited), False)
    output = ROOT / "updated.cvfc"
    export_cvfc_binary(updated, output)
    student = policy(output)
    check_weights(teacher, student)
    worker, e3, _ = histories("arb1312/base", 1412001, teacher, teacher)
    culture, e4, _ = histories("arb1325/culture", 1412001, teacher, teacher)
    result = dict(sha256=digest(output), original=len(original), added=len(visited),
                  relabeled=edits, max_error=max(e1, e2, e3, e4))
    for name, model in (("prior", prior), ("student", student)):
        result[name] = dict(worker=assess(model, worker), culture=assess(model, culture))
    a, b = result["prior"], result["student"]
    assert [(r["kept"], r["later"]) for r in a.values()] == [(118, 125), (133, 148)]
    result["passed"] = (b["worker"]["hits"] >= 33 and
                        all(20*r["kept"] >= 19*r["later"] and not r["lost_settlers"] for r in b.values())
                        and sum(r["kept"] for r in b.values()) > sum(r["kept"] for r in a.values()))
    (ROOT / "relabel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
