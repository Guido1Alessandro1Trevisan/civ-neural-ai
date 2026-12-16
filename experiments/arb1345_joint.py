"""Can a shared additive focus bias specialize cities on a single turn?

With all other tags suppressed, let d = production logit minus food logit.
A strict joint win needs food bias minus production bias > d in the capital
and < d in every satellite. This is also sufficient. Any other tag can be
given an arbitrarily negative bias. This bound does not cover a PLAN that
changes hidden states or attends to the actor.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from arb1329_recovery import SEEDS, read

FOOD = "FOCUS_FOOD"
PROD = "FOCUS_PRODUCTION"


def possible(capital, satellites):
    if not satellites:
        raise ValueError("Need a satellite")
    return capital < min(satellites)


def probe(seed):
    from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

    folder = Path(f"/dev/shm/arb1333/base_{seed}")
    rows = read(folder / "choices.jsonl")
    first = next(r for r in rows if r["sub_id"] == 1)
    assert first["turn"] == first["seat"] == 0
    native = read_cpp_fct1_stream(folder / "g.fct1", allow_truncated=False)
    scores = [l.split()[1:] for l in (folder / "game.log").read_text().splitlines()
              if l.startswith("[fc_scores]")]
    groups = defaultdict(dict)
    for row, line, dec in zip(rows, scores, native.decisions, strict=True):
        t = row["turn"]
        if row["sub_id"] != 2 or not 25 <= t <= 49:
            continue
        actor = row["actor_id"]
        tags = [x["tag"] for x in row["candidates"]]
        assert row["origin"] == "neural" and tags.count(FOOD) == tags.count(PROD) == 1
        assert list(map(int, line[:5])) == [t, 0, 2, actor, len(tags)]
        logits = list(map(float.fromhex, line[5:]))
        assert len(logits) == len(tags) and logits[row["chosen_idx"]] == max(logits)
        assert dec.turn == t and dec.sub_id == 2 and dec.act_feat[11] in (0, 1)
        assert actor not in groups[t]
        groups[t][actor] = (logits[tags.index(PROD)] - logits[tags.index(FOOD)],
                            int(dec.act_feat[11]))
    gaps = []
    bit_correct = 0
    for actors in groups.values():
        if len(actors) < 2 or first["actor_id"] not in actors:
            continue
        cap, flag = actors.pop(first["actor_id"])
        rest = [d for d, _ in actors.values()]
        bit_correct += int(flag == 1 and not any(f for _, f in actors.values()))
        gaps.append(min(rest) - cap)
        assert possible(cap, rest) == (gaps[-1] > 0)
    return dict(seed=seed, turns=len(gaps), shared=sum(g > 0 for g in gaps),
                actor_bit=bit_correct, tied=gaps.count(0))


def evaluate(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Incomplete panel")
    active = [r for r in rows if r["turns"]]
    result = {k: sum(r[k] for r in rows) for k in ("turns", "shared", "actor_bit", "tied")}
    for k in ("shared", "actor_bit"):
        result[k + "_mean"] = mean(r[k] / r["turns"] for r in active) if active else None
    result.update(openings=len(active), passed=len(active) >= 24 and result["shared_mean"] >= .8)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = [probe(s) for s in SEEDS]
    print(json.dumps(dict(summary=evaluate(rows), rows=rows), indent=2))
