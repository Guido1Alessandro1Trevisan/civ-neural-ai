"""Learn an opening option in the production FiLM rows of one frozen v18b policy.

Run from the repository root with PYTHONPATH=scripts:src. Uses native controller
traces, with a separate opening panel for evaluation. Never reads win labels.
"""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from fc_depth_expansion import _native_trace_batches
from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary


ROOT = Path("runs/arb1325")
CHAMPION = "2adc914e1f2ad36e2b087605bd03a8a975803f9a04e21ba4c073edb406eb8052"
WORLD = ("world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel", "mem_prev")
ACTION = ("world_mask", "world_hex_qr", "act_feat", "act_qr", "sub_id",
          "cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask")
CULTURE = {"BUILDING_MONUMENT", "BUILDING_STELE"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy(path):
    return load_cvfc_binary(path, device="cpu").eval().requires_grad_(False)


def score(net, batch):
    return net.score_actions(batch["h"], *(batch[k] for k in ACTION),
                             map_w=batch["map_w"], use_sdpa=False)


@torch.no_grad()
def extract(net, folder, first):
    examples, errors, frozen = [], [], []
    for seed in range(first, first + 36):
        path = Path("/dev/shm") / folder / f"base_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["final_turn"] >= 21
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        choices = list(map(json.loads, (path / "choices.jsonl").read_text().splitlines()))
        scores = [s.split()[1:] for s in (path / "game.log").read_text().splitlines()
                  if s.startswith("[fc_scores]")]
        ids = [i for i, x in enumerate(choices) if x["turn"] <= 20 and
               x["sub_id"] == 1 and len(x["candidates"]) > 1]
        assert sum(choices[i]["turn"] == 0 for i in ids) == 1
        batches = _native_trace_batches(path / "g.fct1", max(ids) + 1)
        for i in ids:
            x, b, line = choices[i], batches[i], scores[i]
            tags = [c["tag"] for c in x["candidates"]]
            assert list(map(int, line[:5])) == [x["turn"], 0, 1, x["actor_id"], len(tags)]
            assert b["sub_id"].item() == 1 and x["origin"] == "neural"
            opening = x["turn"] == 0
            target = x["chosen_idx"]
            plan = b["plan_probs"]
            if opening:
                assert tags[target] == "UNIT_WORKER"
                target, = [j for j, t in enumerate(tags) if t in CULTURE]
                plan = torch.cat([plan, torch.eye(10)])
            expanded = {k: b[k].expand(len(plan), *b[k].shape[1:]) for k in set(WORLD + ACTION)}
            h, _, recorded = net.encode_world(
                *(expanded[k] for k in WORLD), map_w=b["map_w"], use_sdpa=False,
                plan_probs_override=plan)
            assert torch.equal(plan, recorded)
            logits = score(net, dict(expanded, h=h, map_w=b["map_w"]))
            ref = torch.tensor(list(map(float.fromhex, line[5:])))
            error = float((logits[0] - ref).abs().max())
            assert error < 5e-5 and logits[0].argmax() == ref.argmax() == x["chosen_idx"], (seed, i, error)
            errors.append(error)
            if opening:
                frozen.append((logits[1:].argmax(1) == target).int().tolist())
            examples.append(dict(b, h=h[:1], target=target, ref=ref, opening=opening))
    return pack(examples), max(errors), frozen


def pack(rows):
    assert len({x["map_w"] for x in rows}) == 1
    width = max(len(x["ref"]) for x in rows)
    batch = dict(map_w=rows[0]["map_w"])
    for k in ("h", *ACTION):
        values = [x[k] for x in rows]
        if k.startswith("cand_"):
            values = [F.pad(v, (0, 0) * (v.ndim - 2) + (0, width - v.size(1))) for v in values]
        batch[k] = torch.cat(values)
    batch["ref"] = torch.stack([F.pad(x["ref"], (0, width - len(x["ref"])), value=-1e9)
                                for x in rows])
    for key in ("target", "opening"):
        batch[key] = torch.tensor([x[key] for x in rows])
    return batch


def fit(net, batch, shuffle):
    params = [net.sub_film_beta.weight, net.sub_film_gamma.weight]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=.035)
    early, ref = batch["opening"], batch["ref"]
    target = batch["target"][early]
    if shuffle:
        rng = torch.Generator().manual_seed(1325)
        target = torch.multinomial(batch["cand_mask"][early].float(), 1, generator=rng).flatten()
    for _ in range(80):
        logits = score(net, batch)
        # Match the opener with a margin, then spend remaining capacity on retention.
        chosen = logits[early].gather(1, target[:, None]).squeeze(1)
        rival = logits[early].masked_fill(F.one_hot(target, logits.size(1)).bool(), -1e9).amax(1)
        loss = F.relu(.75 + rival - chosen).mean()
        loss = loss + 4 * F.kl_div(logits[~early].log_softmax(1),
                                   ref[~early].softmax(1), reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def evaluate(net, batch):
    logits = score(net, batch)
    assert torch.isfinite(logits).all()
    same = logits.argmax(1) == batch["target"]
    early = batch["opening"]
    return dict(hits=int(same[early].sum()), kept=int(same[~early].sum()),
                later=int((~early).sum()), openings=int(early.sum()))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    parent = Path(json.loads(Path("runs/arb1292/cert/control/summary.json").read_text())["checkpoint"])
    assert digest(parent) == CHAMPION
    ROOT.mkdir(exist_ok=True)
    base = policy(parent)
    train, train_err, _ = extract(base, "arb1309", 1392001)
    print("train", train_err, train["ref"].shape, flush=True)
    student = fit(policy(parent), train, False)
    null = fit(policy(parent), train, True)
    path = ROOT / "culture.cvfc"
    export_cvfc_binary(student, path)
    loaded = policy(path)
    for (key, a), (other, b) in zip(base.iter_inference_tensors(), loaded.iter_inference_tensors(), strict=True):
        assert key == other
        if key in ("sub_film_beta.weight", "sub_film_gamma.weight"):
            assert torch.equal(a[:1], b[:1]) and torch.equal(a[2:], b[2:])
        else:
            assert torch.equal(a, b), key
    test, test_err, frozen = extract(base, "arb1312", 1412001)
    assert torch.equal(score(student, test), score(loaded, test))
    assert (score(base, train) - train["ref"]).abs().max() < 5e-5
    assert (score(base, test) - test["ref"]).abs().max() < 5e-5
    real, shuffled = evaluate(loaded, test), evaluate(null, test)
    passed = (real["hits"] >= 33 and real["later"] > 0 and
              20 * real["kept"] >= 19 * real["later"] and real["hits"] - shuffled["hits"] >= 9)
    result = dict(real=real, shuffled=shuffled, parent=evaluate(base, test),
                  frozen_any=sum(map(any, frozen)), by_plan=list(map(sum, zip(*frozen))),
                  max_error=max(train_err, test_err), sha256=digest(path), passed=passed)
    print(json.dumps(result), flush=True)
    (ROOT / "student.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
