"""H581. Test H580 timing on existing Deity histories, without replaying an engine."""
from collections import Counter
import json
from pathlib import Path

from arb1359_window import WAVES, panel
from arb1360_retry import compare, self_test


def recount(game, delay):
    """Independent event scan on each active turn, including bilateral peace."""
    trace = game["war_trace"]
    incoming = sorted((t, a) for t, a, b, _ in trace["dows"] if b == 0)
    if not incoming:
        return 0, 0
    onset, rival = incoming[0]
    loss = game["cap_loss_turn"] if game["cap_lost"] else None
    for t in range(onset, min(100, game["end_turn"]) + 1):
        if t == loss or (loss is not None and loss < onset):
            break
        if any(turn == t and {a, b} == {0, rival} for turn, a, b in trace["peaces"]):
            break
        if t - onset == delay:
            return 1, int(loss is not None and 5 <= loss - t and loss <= 100)
    return 0, 0


def check(wave):
    panel(wave)  # Validate map mix, seeds, seat and completion.
    path, = Path(f"runs/arb{wave}").glob("screen_*/eval_games.jsonl")
    games = list(map(json.loads, path.read_text().splitlines()))
    result = compare(games)
    for name, delay in (("first", 5), ("retry", 8)):
        calls, timely = zip(*(recount(game, delay) for game in games))
        assert (sum(calls), sum(timely)) == (result[name], result["timely_" + name])
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    self_test()
    primary, *others = WAVES
    assert primary == 1349 and len(others) == 4
    panels = {wave: check(wave) for wave in WAVES}
    replications = sum(panels[w]["verdict"] == "PASS" for w in others)
    passed = panels[primary]["verdict"] == "PASS" and replications >= 3
    total = sum((Counter({k: v for k, v in p.items() if k != "verdict"})
                 for p in panels.values()), Counter())
    print(json.dumps(dict(panels=panels, totals=total, replications=replications,
                          passed=passed), indent=2))
