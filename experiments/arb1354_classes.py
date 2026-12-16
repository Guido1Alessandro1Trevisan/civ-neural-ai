"""Post hoc H563. Re-score the fixed option using vanilla production classes.

Run with PYTHONPATH=scripts:src. Use labels only for scoring. Report native
precision sensitivity on non-scripted choices, which have FP32 recordings.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from arb1354_abstain import GOALS, OUT, predict, read_bank, train


def classes():
    from fc_local_fow_cert import DEFAULT_DB

    path = Path(DEFAULT_DB)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "82ee8a7d0e9688e3d76ed51f5f682665ab39247012d7839cb7e68a05827da786")
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        return dict(db.execute("SELECT Type, Class FROM Units UNION ALL "
                               "SELECT Type, BuildingClass FROM Buildings"))


def menus(folder, start, stop, arm):
    from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

    for seed in range(start, start+36):
        p = Path("/dev/shm")/folder/f"{arm}_{seed}"
        audit = json.loads((p/"audit.json").read_text())
        assert audit["seat"] == 0 and audit["final_turn"] == stop
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (p/"game.log").read_text()
        trace = read_cpp_fct1_stream((p/"g.fct1").read_bytes(), allow_truncated=False)
        native = iter(trace.decisions)
        scripts = 0
        for r in map(json.loads, (p/"choices.jsonl").read_text().splitlines()):
            assert r["seat"] == 0
            dec = None
            if r["origin"] == "neural":
                dec = next(native)
                assert (dec.seat, dec.turn, dec.sub_id, dec.num_cands, dec.chosen_idx) == (
                    0, r["turn"], r["sub_id"], len(r["candidates"]), r["chosen_idx"])
            else:
                assert r["origin"] == "replay_script" and arm == "plan" and r["sub_id"] == 1
                assert r["candidates"][r["chosen_idx"]]["tag"] == "BUILDING_SHRINE"
                scripts += 1
            if r["sub_id"] == 1:
                x = np.array([a["feat"] for a in r["candidates"]], dtype=np.float32)
                assert x.shape[1] == 16 and np.isfinite(x).all()
                if dec is not None:
                    assert np.allclose(x, dec.cand_feat, atol=1e-5, rtol=6e-5)
                yield seed, x, None if dec is None else dec.cand_feat, [a["tag"] for a in r["candidates"]]
        assert next(native, None) is None and scripts == int(arm == "plan")


def score(model, data, lookup):
    rounded = predict(model, [r[1] for r in data])
    native = predict(model, [r[1] if r[2] is None else r[2] for r in data])
    for (seed, _, fp, tags), p, q in zip(data, rounded, native, strict=True):
        for j, goal in enumerate(GOALS[1:], 1):
            actual = [t for t in tags if lookup.get(t) == lookup[goal]]
            assert len(actual) <= 1
            yield dict(seed=seed, goal=goal, want=next(iter(actual), None),
                       chosen=tags[p[j]-1] if p[j] else None, native=fp is not None,
                       changed=p[j] != q[j])


def report(rows):
    result = {}
    passed = True
    for goal in GOALS[1:]:
        sub = [r for r in rows if r["goal"] == goal]
        result[goal] = {}
        for flag, label in ((True, "choose"), (False, "defer")):
            group = [r for r in sub if bool(r["want"]) == flag]
            n = len(group)
            starts = len({r["seed"] for r in group})
            hits = sum(r["want"] == r["chosen"] for r in group)
            result[goal][label] = [hits, n, starts]
            passed &= starts >= 10 and hits >= (.9 if flag else .99)*n
    subs = [r for r in rows if r["want"] and r["want"] != r["goal"]]
    n = len({r["seed"] for r in subs})
    hits = sum(r["want"] == r["chosen"] for r in subs)
    return dict(goals=result, replacements=Counter(r["want"] for r in subs),
                replacement_hits=[hits, len(subs), n], native_comparisons=sum(r["native"] for r in rows),
                precision_changes=sum(r["changed"] for r in rows),
                exact_tag_errors=sum(r["chosen"] != (r["goal"] if r["goal"] == r["want"] else None)
                                     for r in rows),
                class_errors=sum(r["chosen"] != r["want"] for r in rows),
                passed=passed and n >= 3 and hits >= .9*len(subs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    torch.set_num_threads(1)
    net = train(read_bank("arb1347", "base", 1392001))
    lookup = classes()
    panels = {"independent": ("arb1312", 1412001, 21, "base"),
              "shrine": ("arb1353", 1449001, 51, "plan")}
    all_rows, output = [], {}
    for name, args in panels.items():
        rows = list(score(net, list(menus(*args)), lookup))
        assert len({r["seed"] for r in rows}) == 36
        output[name] = report(rows)
        all_rows.extend(rows)
    output["pooled"] = report(all_rows)
    (OUT/"class_decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in all_rows))
    print(json.dumps(output, indent=2))
