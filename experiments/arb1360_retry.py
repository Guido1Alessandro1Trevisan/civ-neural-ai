"""Compare two activation times on identical Dev-Deity histories."""
from arb1359_window import window


def compare(games):
    counts = dict(first=0, retry=0, timely_first=0, timely_retry=0)
    for game in games:
        start, stop = window(game)
        if start is None:
            continue
        for label, delay in (("first", 5), ("retry", 8)):
            if start + delay < stop:
                counts[label] += 1
                if game["cap_lost"] and start + delay + 5 <= game["cap_loss_turn"] <= 100:
                    counts["timely_" + label] += 1
    passed = (counts["timely_retry"] >= 4
              and 4 * counts["timely_retry"] >= 3 * counts["timely_first"]
              and counts["first"] - counts["retry"] >= 2)
    return dict(counts, verdict="PASS" if passed else "FALSIFIED")


def self_test():
    game = dict(war_trace=dict(dows=[[20, 1, 0, 0]], peaces=[]),
                cap_lost=True, cap_loss_turn=33, end_turn=100)
    short = dict(game, war_trace=dict(dows=[[20, 1, 0, 0]], peaces=[[28, 0, 1]]),
                 cap_lost=False)
    assert compare([game]*4 + [short]*2)["verdict"] == "PASS"
    assert compare([game]*4 + [short])["verdict"] == "FALSIFIED"
    assert compare([dict(game, cap_loss_turn=32)])["timely_retry"] == 0
    assert compare([dict(game, war_trace=dict(dows=[], peaces=[]))])["first"] == 0
