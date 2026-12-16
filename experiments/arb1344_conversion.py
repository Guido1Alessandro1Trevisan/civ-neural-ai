"""H537. Count availability of winning capital rescues in paired defense archives.

All selections here use hindsight. This bounds a mechanism on these starts
only, and provides no evidence that a policy could identify the rescues.
"""
import json
from collections import Counter
from pathlib import Path


def read(folder, level):
    receipt = json.loads((folder / "eval_receipt.json").read_text())
    assert receipt["ok"] and receipt["failed_games"] == receipt["cp_leak"] == 0
    start, n = receipt["seed_start"], receipt["n_seeds"]
    assert start >= 1040001 and len(receipt["checkpoint_sha256"]) == 64
    with (folder / "eval_games.jsonl").open() as stream:
        games = sorted(map(json.loads, stream), key=lambda x: x["seed"])
    assert len(games) == receipt["total_games"] == n
    assert Counter(g["map"] for g in games) == receipt["map_counts"]
    for seed, g in enumerate(games, start):
        assert (g["seed"], g["difficulty"]) == (seed, level)
        assert g["engine_hash"] == receipt["engine_sha256"]
        assert g["seat"] == g["rc"] == g["unhandled"] == g["cp_leak"] == 0
        assert g["summary_valid"] and not g["missing_audit"]
        assert g["official_win"] in (True, False) and g["cap_lost"] in (True, False)
    return receipt["checkpoint_sha256"], games


def matched(a, b):
    for key in ("seed", "difficulty", "map", "seat_civ", "seat_leader", "major_civs",
                "major_leaders", "engine_hash", "db_hash", "lua_hash"):
        assert a[key] == b[key], key


def panel(wave, level):
    if wave == 1093:
        root, = Path("runs").glob("arb1093_v17*")
        prefix = level + "_ens2_logit_"
        turn, names = 40, ("base", "buy_def_t40_220", "buy_repos_t40_220")
    else:
        root, = Path("runs").glob("arb1097_bm2*")
        prefix = "eval_" + level + "_tight_awr_perm"
        turn, names = 80, ("", "_buy_repos_t80_220")
    hashes, arms = zip(*(read(root / (prefix + name), level) for name in names))
    assert len(set(hashes)) == 1
    assert len(arms[0]) == (360 if wave == 1097 and level == "emperor" else 180)
    for a, *others in zip(*arms, strict=True):
        for name, b in zip(names[1:], others, strict=True):
            matched(a, b)
            bias = "buy_defender" if "buy_def" in name else "buy_and_reposition"
            assert b["engine_env"] == dict(a["engine_env"], CIV5_FC_PLAN_BIAS=bias,
                                          CIV5_FC_PLAN_BIAS_STRENGTH="4.0",
                                          CIV5_FC_PLAN_START_TURN=str(turn),
                                          CIV5_FC_PLAN_END_TURN="220")
        yield [a["seed"], level, *[[int(g["official_win"]), int(g["cap_lost"])]
                                    for g in [a, *others]]]


def count(rows):
    counts = Counter()
    for _, _, (win, lost), *arms in rows:
        # The union is over alternatives at one opening, never over separate games.
        saves = [lost and not l for w, l in arms]
        gains = [w and not win for w, l in arms]
        counts.update(n=1, any_save=int(any(saves)), any_gain=int(any(gains)),
                      converted=int(any(s and g for s, g in zip(saves, gains, strict=True))))
        for (w, l), label in zip(arms[::-1], ("combined", "buy")):
            counts.update({label + "_net_wins": w-win, label + "_net_saves": lost-l})
    return dict(counts)


def evaluate(rows):
    assert len(rows) == len({r[0] for r in rows}) == 540
    pool = count([r for r in rows if r[1] != "deity"])
    return dict(by_level={k: count([r for r in rows if r[1] == k]) for k in sorted({r[1] for r in rows})},
                pooled=pool, ceiling_pp=100 * pool["converted"] / pool["n"],
                passed=20 * pool["converted"] >= pool["n"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    data = Path(__file__).with_suffix(".json")
    import sys
    if sys.argv[1:] == ["--extract"]:
        banks = {w: [r for level in levels for r in panel(w, level)]
                 for w, levels in [(1093, ["emperor", "immortal", "deity"]),
                                   (1097, ["emperor", "immortal"])]}
        for rows in banks.values():
            evaluate(rows)
        data.write_text(json.dumps(banks, separators=(",", ":")) + "\n")
    print(json.dumps({w: evaluate(rows) for w, rows in json.loads(data.read_text()).items()}, indent=2))
