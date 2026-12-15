"""Exercise controller-local drivers beyond dry run, without launching a fleet."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def driver(number):
    root = Path(__file__).resolve().parents[1]
    path = next((root / "runs").glob(f"arb{number}_*/run_eval.py"), None)
    if path is None:
        pytest.skip("Controller-local run directory unavailable")
    spec = importlib.util.spec_from_file_location(f"arb{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("number", [1160, 1163, 1164])
def test_real_futility_call_and_discordance_direction(number):
    mod = driver(number)
    base = [dict(difficulty="emperor", map="Continents", seed=i, official_win=i < 30)
            for i in range(180)]
    cand = [dict(r, official_win=30 <= r["seed"] < 36) for r in reversed(base)]
    stats = mod.summarize_paired(base, cand)["sequential_stats"]
    assert (stats["cand_only_wins"], stats["base_only_wins"]) == (6, 30)
    assert stats["decision"] == "stop_futile"
    assert mod.summarize_paired(base[:-1], cand[1:])["sequential_stats"]["decision"] == "continue"


@pytest.mark.parametrize("harm", [True, False])
def test_cached_confirmation_stops_only_for_proven_harm(tmp_path, monkeypatch, harm):
    mod = driver(1163)
    monkeypatch.setattr(mod, "RUN_DIR", tmp_path)
    monkeypatch.setattr(mod, "verify_preconditions", lambda: {})
    monkeypatch.setattr(mod, "check_budget", lambda: 400)
    monkeypatch.setattr(mod, "_sha256", lambda p: "engine")
    monkeypatch.setattr(sys, "argv", ["run_eval.py"])
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected fleet call"))
    for wave, slices in enumerate((mod.WAVE1_SLICES, mod.WAVE2_SLICES), 1):
        for diff, map_name, start, n in slices:
            for arm in ("tight_awr_perm", "ens3_imm_def_prob"):
                folder = tmp_path / f"eval_w{wave}_{diff}_{map_name.lower()}_{arm}"
                folder.mkdir()
                (folder / "eval_summary.json").write_text("{}")
                with (folder / "eval_games.jsonl").open("w") as stream:
                    for i in range(n):
                        win = i < 10 if arm == "tight_awr_perm" else (i < 1 if harm else i < 9)
                        row = dict(difficulty=diff, map=map_name, seed=start+i, official_win=win,
                                   cp_leak=0, summary_valid=True, engine_hash="engine",
                                   engine_env=mod.fleet.CANONICAL_V26_PURE_NEURAL_ENV)
                        print(json.dumps(row), file=stream)
    assert mod.main() == 0
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["futility_stopped"] is harm
    assert result["pooled"]["n_pairs"] == (180 if harm else 360)
