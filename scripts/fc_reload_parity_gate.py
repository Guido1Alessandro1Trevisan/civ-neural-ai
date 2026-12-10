#!/usr/bin/env python3
"""Gate 0 save/reload parity check for PureCivFormer full-control binaries (Bug #25 / #26).

Runs three headless games with one binary + one `.cvfc`:
  v  : virgin T0..T(save+post)
  s  : T0..T(save+1) writing a `--save-turn` snapshot
  r  : `--load-save` snapshot, `post` turns        (r2: same again, for reload-vs-reload determinism)

and reports three separate things, because they fail for different reasons:
  1. neural-seat parity  : consecutive post-reload turns on which every recorded Seat-0 decision
                           (sub_id, chosen_idx, old_logp, mem_prev, plan_probs) is bit-identical to virgin.
                           Turn `save+1` failing with mem_prev == 0 is the Bug #25 signature
                           (WorldEncodeCache not serialized).
  2. world parity        : first turn on which any major civ's summary.csv row differs (ignoring the
                           `rec_*_units` telemetry columns), and which player diverges first. An AI player
                           diverging before Seat 0 is the Bug #26 signature (non-neural AI state).
  3. reload determinism  : r vs r2 byte-identical `.fct1` + summary.csv (required for counterfactual
                           branching, where forks are compared against each other, not against virgin).

Exit code: 0 if recurrent memory is restored, neural-seat parity holds for
min(--min-neural-turns, turns until the world itself diverges) turns, and reload-vs-reload is
bit-exact; 2 otherwise. World parity is reported but only enforced with --require-world-parity.
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts"))
sys.path.insert(0, str(_REPO / "src"))

TELEMETRY_ONLY_COLS = frozenset({"rec_land_units", "rec_naval_units"})

DEFAULT_ENGINE_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    "CIV5_FC_VARLEN_WORLD": "1",
    "CIV5_FC_V26_SPACE_CONV": "1",
    "CIV5_FC_SIEGE_KEEP_ALL": "1",
    "CIV5_FC_STRICT_AUDIT": "1",
    "CIV5_FC_FEAT_SCHEMA": "2",
    "OMP_NUM_THREADS": "1",
}


def _lua_flags(lua_root: Path) -> List[str]:
    flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        if (lua_root / sub).is_dir():
            flags += ["--scripts", str(lua_root / sub)]
    if not flags and lua_root.exists():
        flags += ["--scripts", str(lua_root)]
    return flags


def _run(args: argparse.Namespace, tag: str, extra: List[str], turns: int) -> Path:
    gdir = Path(args.work_dir) / tag
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True)
    shutil.copyfile(args.db, gdir / "equal.db")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_") and k != "LD_PRELOAD"}
    env.update(DEFAULT_ENGINE_ENV)
    env.update({
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": str(args.weights),
        "CIV5_FC_TEMP": f"{args.temp:.3f}",
        "CIV5_FC_SEED": str(args.seed),
        "CIV5_FC_AUDIT_PATH": str(gdir / "audit.json"),
        "CIV5_FC_FCT1_PATH": str(gdir / "g.fct1"),
    })
    if args.opp_handicap and args.opp_handicap != "HANDICAP_PRINCE":
        env.update({"CIV5_VARIANT_MASK": "1", "CIV5_NN_OPPONENT_HANDICAP": args.opp_handicap,
                    "CIV5_NN_OPPONENT_HANDICAP_PCT": "100"})
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [str(args.binary), "--db", str(gdir / "equal.db"), "--text-db", "", "--logs", "",
           *_lua_flags(Path(args.lua)), "--map", args.map, "--size", "WORLDSIZE_SMALL",
           "--speed", "GAMESPEED_QUICK", "--handicap", "HANDICAP_PRINCE", "--players", "6",
           "--seed", str(args.seed), "--turns", str(turns),
           "--summary", str(gdir / "summary.csv"), *extra]
    proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=args.timeout, check=False)
    (gdir / "log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"{tag}: engine rc={proc.returncode}: {(proc.stderr or '')[-400:]}")
    return gdir


def _summary_rows(path: Path) -> Dict[Tuple[int, str], Dict[str, str]]:
    with open(path, newline="") as fp:
        return {(int(r["turn"]), r["player"]): r for r in csv.DictReader(fp)}


def compare_world(virgin_csv: Path, reload_csv: Path) -> Dict[str, Any]:
    """First real (non-telemetry) summary.csv divergence per player between virgin and reload."""
    a, b = _summary_rows(virgin_csv), _summary_rows(reload_csv)
    first: Dict[str, Tuple[int, List[str]]] = {}
    common_turns = sorted({t for (t, _p) in a} & {t for (t, _p) in b})
    for key in sorted(set(a) & set(b)):
        cols = [k for k in a[key] if k not in TELEMETRY_ONLY_COLS and a[key][k] != b[key].get(k)]
        if cols and key[1] not in first:
            first[key[1]] = (key[0], cols[:4])
    order = sorted(first.items(), key=lambda kv: kv[1][0])
    return {
        "common_turns": len(common_turns),
        "first_divergence_turn": order[0][1][0] if order else None,
        "first_divergent_player": order[0][0] if order else None,
        "seat0_first_divergence_turn": first["0"][0] if "0" in first else None,
        "per_player_first_divergence": {p: {"turn": t, "cols": c} for p, (t, c) in order},
    }


def _seat0_decisions(fct1: Path) -> Dict[int, List[Dict[str, Any]]]:
    import fc_online_actor_worker as worker  # noqa: WPS433

    rows = worker.parse_fct1_with_returns(
        fct1, {t: 0.0 for t in range(2000)}, seed=1, unit_order_keep_prob=1.0, micro_keep_prob=1.0,
        rng=np.random.default_rng(0), siege_keep_all=True)
    out: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(int(r["turn"]), []).append(r)
    return out


def compare_neural_seat(virgin_fct1: Path, reload_fct1: Path) -> Dict[str, Any]:
    """Count consecutive post-reload turns with bit-identical Seat-0 decisions, log-probs and memory."""
    v, r = _seat0_decisions(virgin_fct1), _seat0_decisions(reload_fct1)
    exact_turns = 0
    exact_decisions = 0
    first_bad: Optional[Dict[str, Any]] = None
    for t in sorted(r):
        if t not in v:
            break
        ok = len(v[t]) == len(r[t])
        n_ok = 0
        for dv, dr in zip(v[t], r[t]):
            same = (int(dv["sub_id"]) == int(dr["sub_id"]) and int(dv["chosen_idx"]) == int(dr["chosen_idx"])
                    and float(dv["old_logp"]) == float(dr["old_logp"])
                    and np.array_equal(dv["w"]["mem_prev"], dr["w"]["mem_prev"])
                    and np.array_equal(dv["w"]["plan_probs"], dr["w"]["plan_probs"]))
            n_ok += int(same)
            ok = ok and same
        if not ok:
            first_bad = {
                "turn": t, "n_virgin": len(v[t]), "n_reload": len(r[t]), "n_identical": n_ok,
                "reload_first_mem_abs_sum": float(np.abs(r[t][0]["w"]["mem_prev"]).sum()),
            }
            break
        exact_turns += 1
        exact_decisions += n_ok
    return {"bit_exact_turns": exact_turns, "bit_exact_decisions": exact_decisions,
            "first_mismatch": first_bad,
            "mem_zero_after_reload": bool(first_bad is not None and exact_turns == 0
                                          and first_bad["reload_first_mem_abs_sum"] == 0.0)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--db", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--work-dir", default="/tmp/fc_reload_parity_gate")
    ap.add_argument("--map", default="Pangaea.lua")
    ap.add_argument("--seed", type=int, default=950001)
    ap.add_argument("--opp-handicap", default="HANDICAP_KING")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--save-turn", type=int, default=60)
    ap.add_argument("--post-turns", type=int, default=40)
    ap.add_argument("--min-neural-turns", type=int, default=3)
    ap.add_argument("--require-world-parity", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if 900001 <= args.seed <= 900036:
        ap.error("sealed Deity seeds 900001..900036 must stay untouched")

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    snap = work / f"s{args.save_turn}.bin"
    v = _run(args, "v", [], args.save_turn + args.post_turns)
    _run(args, "s", ["--save-turn", str(args.save_turn), "--save-out", str(snap)], args.save_turn + 1)
    r = _run(args, "r", ["--load-save", str(snap)], args.post_turns)
    r2 = _run(args, "r2", ["--load-save", str(snap)], args.post_turns)

    neural = compare_neural_seat(v / "g.fct1", r / "g.fct1")
    world = compare_world(v / "summary.csv", r / "summary.csv")
    determinism = {
        "fct1_identical": filecmp.cmp(r / "g.fct1", r2 / "g.fct1", shallow=False),
        "summary_identical": filecmp.cmp(r / "summary.csv", r2 / "summary.csv", shallow=False),
    }
    # The neural seat can only stay bit-exact while the world it observes is identical, so the
    # required window is capped by the first (non-neural) world divergence turn (Bug #26).
    world_div = world["first_divergence_turn"]
    world_window = args.post_turns if world_div is None else max(1, int(world_div) - args.save_turn - 1)
    required_turns = max(1, min(args.min_neural_turns, world_window))
    neural["required_bit_exact_turns"] = required_turns
    ok = (not neural["mem_zero_after_reload"]
          and neural["bit_exact_turns"] >= required_turns
          and determinism["fct1_identical"] and determinism["summary_identical"])
    if args.require_world_parity:
        ok = ok and world["first_divergence_turn"] is None
    res = {"ok": bool(ok), "binary": str(args.binary), "seed": args.seed, "map": args.map,
           "opp_handicap": args.opp_handicap, "save_turn": args.save_turn,
           "neural_seat": neural, "world": world, "reload_vs_reload": determinism}
    print(json.dumps(res, indent=None if args.json else 2, sort_keys=True))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
