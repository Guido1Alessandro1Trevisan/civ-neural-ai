"""Unit tests for Stage-1 Tactical Capacity Diagnostic & FoW-Legal Expert Iteration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_tactical_ei_diagnostic as ei  # noqa: E402


def test_split_king_siege_saves_zero_overlap_and_map_balanced() -> None:
    manifest = {
        "entries": [
            {"difficulty": "king", "map": "Pangaea.lua", "seed": 8500001 + i, "save_turn": 80 + i, "save_rel": f"p{i}.Civ5Save"}
            for i in range(44)
        ] + [
            {"difficulty": "king", "map": "Continents.lua", "seed": 8600001 + i, "save_turn": 90 + i, "save_rel": f"c{i}.Civ5Save"}
            for i in range(28)
        ] + [
            {"difficulty": "emperor", "map": "Pangaea.lua", "seed": 8700001 + i, "save_turn": 70 + i, "save_rel": f"e{i}.Civ5Save"}
            for i in range(20)
        ]
    }
    train, test = ei.split_king_siege_saves(manifest, difficulty="king", n_train=50)
    assert len(train) == 50
    assert len(test) == 22
    assert all(e["difficulty"] == "king" for e in train + test)
    train_seeds = {e["seed"] for e in train}
    test_seeds = {e["seed"] for e in test}
    assert len(train_seeds & test_seeds) == 0
    # Both splits contain both map types
    assert len({e["map"] for e in train}) == 2
    assert len({e["map"] for e in test}) == 2


def test_tactical_ranking_rejects_cp_leak_and_prioritizes_survival_then_kd() -> None:
    leaked = {"ok": True, "cp_leak": 1, "cap_lost": False, "cities_lost": 0, "kills_total": 50, "losses_total": 0, "recs": [{"a": 1}]}
    lost_high_kd = {"ok": True, "cp_leak": 0, "cap_lost": True, "cities_lost": 2, "kills_total": 30, "losses_total": 5, "recs": [{"a": 2}]}
    surv_low_kd = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 1, "kills_total": 8, "losses_total": 10, "recs": [{"a": 3}]}
    surv_clean_kd = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 14, "losses_total": 4, "recs": [{"a": 4}]}

    best = ei.select_best_tactical_rollout([leaked, lost_high_kd, surv_low_kd, surv_clean_kd])
    assert best is surv_clean_kd
    # If only leaked exists, returns None
    assert ei.select_best_tactical_rollout([leaked]) is None
    # Greedy baseline wins if strictly better than all stochastic samples
    greedy_better = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 20, "losses_total": 2, "recs": [{"a": 9}]}
    best2 = ei.select_best_tactical_rollout([surv_low_kd, surv_clean_kd], greedy_baseline=greedy_better, require_beat_or_tie_greedy=True)
    assert best2 is greedy_better


def test_summarize_rollout_group_pooled_kd() -> None:
    rows = [
        {"cap_lost": False, "cities_lost": 0, "kills_total": 12, "losses_total": 4, "major_kills": 10, "major_losses": 4, "cp_leak": 0},
        {"cap_lost": True, "cities_lost": 2, "kills_total": 3, "losses_total": 11, "major_kills": 2, "major_losses": 10, "cp_leak": 0},
    ]
    s = ei.summarize_rollout_group(rows)
    assert s["n"] == 2
    assert s["cap_lost"] == 1
    assert s["cap_lost_pct"] == 50.0
    assert s["pooled_kd"] == 1.0  # 15 / 15 pooled, NOT mean-of-ratios!
    assert s["major_kd"] == round(12 / 14, 3)
    assert s["cp_leak"] == 0


def test_worker_helpers_exist_and_load_save_turns_is_relative_horizon(tmp_path, monkeypatch) -> None:
    """Regression: the first two Phase-1 launches died on nonexistent worker helpers, and a third
    would have run 132T instead of 40T because `--turns` is relative under `--load-save`."""
    for name in ("_discover_lua_flags", "build_engine_env", "parse_fct1_with_returns", "pack_31key_batch_npz"):
        assert hasattr(ei.worker_mod, name), name
    for name in ("parse_audit_json", "parse_summary_csv", "parse_events_csv"):
        assert hasattr(ei.fc_eval, name), name

    captured = {}

    class _Proc:
        returncode = 1
        stdout = ""
        stderr = ""

    def _fake_run(cmd, **kw):
        captured["cmd"] = list(cmd)
        return _Proc()

    monkeypatch.setattr(ei.subprocess, "run", _fake_run)
    db = tmp_path / "equal.db"
    db.write_bytes(b"x")
    entry = {"save_rel": "s.Civ5Save", "seed": 8500001, "difficulty": "king", "map": "Pangaea.lua", "save_turn": 92, "horizon_turns": 40}
    res = ei.run_one_siege_rollout(
        entry, bank_dir=tmp_path, binary="/bin/false", checkpoint="w.cvfc", db_path=str(db),
        lua_path=str(tmp_path), lua_flags=[], temp=0.35, rep=1, record_fct1=True,
    )
    cmd = captured["cmd"]
    assert cmd[cmd.index("--turns") + 1] == "40"
    assert "--load-save" in cmd
    assert res["ok"] is False
