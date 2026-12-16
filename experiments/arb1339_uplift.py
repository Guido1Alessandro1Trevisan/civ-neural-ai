"""H522. Fit the value of a defense commitment using paired terminal outcomes.

Run with --extract on the controller, or without flags on the companion data.
This is a retrospective screening exercise on previously inspected games.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_suffix(".jsonl")
LEVELS = ("emperor", "immortal")
FEATURES = "cities pop sci prod gpt treasury happiness techs military military_units workers improved_plots wonders".split()
FLAGS = dict(CIV5_FC_PLAN_BIAS="buy_and_reposition", CIV5_FC_PLAN_BIAS_STRENGTH="4.0",
             CIV5_FC_PLAN_START_TURN="80", CIV5_FC_PLAN_END_TURN="220")


def extract():
    root = Path("runs/arb1097_bm2_cppo_bh_c54_and_t80_defense_eval")
    for level, n in zip(LEVELS, (360, 180)):
        arms = []
        for suffix in ("", "_buy_repos_t80_220"):
            folder = root / f"eval_{level}_tight_awr_perm{suffix}"
            receipt = json.loads((folder / "eval_receipt.json").read_text())
            assert receipt["ok"] and receipt["failed_games"] == receipt["cp_leak"] == 0
            assert receipt["checkpoint_sha256"] == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
            games = list(map(json.loads, (folder / "eval_games.jsonl").read_text().splitlines()))
            assert len(games) == receipt["n_seeds"] == n
            for g in games:
                assert g["difficulty"] == level and g["engine_hash"] == receipt["engine_sha256"]
                assert g["seat"] == g["unhandled"] == g["cp_leak"] == g["rc"] == 0
                assert g["summary_valid"] and not g["missing_audit"]
            arms.append(sorted(games, key=lambda z: z["seed"]))
        for a, b in zip(*arms, strict=True):
            for k in ("seed", "map", "major_civs", "major_leaders", "db_hash", "lua_hash", "engine_hash"):
                assert a[k] == b[k]
            assert not FLAGS.keys() & a["engine_env"].keys()
            assert b["engine_env"] == a["engine_env"] | FLAGS
            state = a["snapshots"]["t50"]
            assert state == b["snapshots"]["t50"] and state["turn"] == 50
            yield dict(seed=a["seed"], level=level, x=[state[k] for k in FEATURES],
                       win=[int(g["official_win"]) for g in (a, b)],
                       lost=[int(g["cap_lost"]) for g in (a, b)])


def routes(x, win, lost, folds):
    # Prediction is independent of the held-out outcomes. Risk is a
    # retrospective comparator with the same switch count in each fold.
    direct, risk = np.zeros((2, len(x)), dtype=bool)
    targets = np.stack([win[:, 1] - win[:, 0], lost[:, 0]], axis=1)
    for f in range(5):
        train = folds != f
        test = np.flatnonzero(~train)
        scale = x[train].std(0)
        z = (x - x[train].mean(0)) / np.where(scale > 0, scale, 1.)
        mean = targets[train].mean(0)
        xx = z[train]
        coef = np.linalg.solve(xx.T @ xx + 20 * np.eye(x.shape[1]), xx.T @ (targets[train] - mean))
        effect, danger = (z[test] @ coef + mean).T
        direct[test] = effect > 0
        rank = np.argsort(-danger, kind="stable")
        risk[test[rank[:direct[test].sum()]]] = True
    return direct, risk


def evaluate(rows):
    expected = list(range(1042001, 1042541))
    if [r["seed"] for r in rows] != expected or [r["level"] for r in rows] != ["emperor"]*360 + ["immortal"]*180:
        raise ValueError("Require the complete ordered development panel")
    x, w, l = [np.array([r[k] for r in rows], dtype=float) for k in ("x", "win", "lost")]
    if x.shape != (540, len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid T50 features")
    for y in (w, l):
        if y.shape != (540, 2) or not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid paired outcome")
    folds = np.r_[np.repeat(np.arange(5), 72), np.repeat(np.arange(5), 36)]
    direct, risk = routes(x, w, l, folds)
    out = {}
    for name, mask in (("direct", direct), ("risk", risk), ("always", np.ones(len(x), bool))):
        result = {}
        for level, idx in (("emperor", slice(0, 360)), ("immortal", slice(360, 540)), ("all", slice(None))):
            switch = mask[idx]
            delta = (w[idx, 1] - w[idx, 0]) * switch
            saved = (l[idx, 0] - l[idx, 1]) * switch
            result[level] = dict(n=len(delta), switches=int(switch.sum()), control_wins=int(w[idx, 0].sum()),
                                 gains=int(sum(delta > 0)), losses=int(sum(delta < 0)), net=int(delta.sum()),
                                 saved=int(saved.sum()), discordant=int(np.count_nonzero(delta)))
        out[name] = result
    a = out["direct"]["all"]
    out["passed"] = (a["net"] >= 27 and a["saved"] >= 54 and 100*a["gains"] >= 62*a["discordant"]
                     and all(out["direct"][k]["net"] > 0 for k in LEVELS))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        panel = list(extract())
        evaluate(panel)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in panel))
    print(json.dumps(evaluate(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
