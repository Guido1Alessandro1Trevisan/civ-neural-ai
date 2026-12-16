#!/usr/bin/env python3
"""Tests for Eval Fleet 2.5x-4.5x zero-bias speedups (`scripts/fc_eval.py` & `scripts/fc_eval_fleet.py`)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_lab_coord as coord  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_spot_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fleet, "DEFAULT_SPOT_HEALTH_PATH", tmp_path / "spot_health.json")
    monkeypatch.setattr(fleet, "DEFAULT_WARM_VMS_PATH", tmp_path / "warm_vms.json")
    monkeypatch.setattr(fleet, "DEFAULT_EXPERIMENT_LEDGER_PATH", tmp_path / "EXPERIMENT_LEDGER.jsonl")
    monkeypatch.setattr(fleet, "DEFAULT_REGISTRY_DB_PATH", tmp_path / "scientific_registry.db")


# ---------------------------------------------------------------------------
# Helpers for synthetic Stage-1 / Stage-2 paired game rows
# ---------------------------------------------------------------------------
def _make_game_row(
    *,
    arm: str,
    difficulty: str,
    seed: int,
    seat: int = 0,
    map_name: str = "Pangaea.lua",
    official_win: bool = False,
    non_time_win: bool = False,
    cp_leak: int = 0,
    bankrupt_turns: int = 10,
    seat_dows: int = 0,
) -> Dict[str, Any]:
    return {
        "arm": arm,
        "difficulty": difficulty,
        "seed": seed,
        "seat": seat,
        "map": map_name,
        "engine_hash": "engine",
        "db_hash": "db",
        "lua_hash": "lua",
        "seat_civ": "A",
        "seat_leader": "X",
        "major_civs": {"0": "A", "1": "B"},
        "major_leaders": {"0": "X", "1": "Y"},
        "missing_audit": False,
        "rc": 0,
        "summary_valid": True,
        "official_ended": True,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": bool(official_win and not non_time_win),
        "rival_win": not official_win,
        "victory_type": "SPACE" if non_time_win else ("TIME" if official_win else "CUTOFF"),
        "end_turn": 300 if non_time_win else 360,
        "cp_leak": cp_leak,
        "unhandled": 0,
        "neural_ownership_pct": 100.0 if cp_leak == 0 else 99.5,
        "score": 1200 if official_win else 800,
        "score_rank": 1 if official_win else 3,
        "zero_wonder_vts": 0.35 if official_win else 0.15,
        "zero_wonder_vts_rank": 1 if official_win else 3,
        "t100_cities": 4,
        "t100_workers": 4,
        "t200_sci": 250,
        "bankrupt_turns": bankrupt_turns,
        "unhappy_turns": 2,
        "apollo_done_turn": 260 if non_time_win else None,
        "ss_parts_offered": 6 if non_time_win else 0,
        "ss_parts_picked": 6 if non_time_win else 0,
        "ss_parts_added": 6 if non_time_win else 0,
        "ss_launched": non_time_win,
        "seat_dows": seat_dows,
        "cap_lost": False,
        "snapshots": {
            "t100": {"cities": 4, "workers": 4, "sci": 60, "alive": True},
            "t150": {"cities": 4, "workers": 4, "sci": 140, "alive": True},
            "t200": {"cities": 4, "workers": 4, "sci": 250, "alive": True},
            "terminal": {"cities": 4, "workers": 4, "sci": 400, "techs": 70, "alive": True},
        },
    }


def _make_clean_stage1_games(
    *,
    n_seeds: int = 18,
    seed_start: int = 899501,
    prince_champ_wins: int = 9,
    prince_cand_wins: int = 11,
    king_champ_wins: int = 2,
    king_cand_wins: int = 6,
    champ_bankr: int = 18,
    cand_bankr: int = 14,
    champ_dow_games: int = 0,
    cand_dow_games: int = 0,
    cand_cp_leak_on_first: int = 0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for idx in range(n_seeds):
        seed = seed_start + idx
        mp = maps[idx % 3]
        # Prince paired
        rows.append(
            _make_game_row(
                arm="champion",
                difficulty="prince",
                seed=seed,
                map_name=mp,
                official_win=idx < prince_champ_wins,
                non_time_win=idx < max(0, prince_champ_wins - 4),
                bankrupt_turns=champ_bankr,
                seat_dows=1 if idx < champ_dow_games else 0,
            )
        )
        rows.append(
            _make_game_row(
                arm="challenger",
                difficulty="prince",
                seed=seed,
                map_name=mp,
                official_win=idx < prince_cand_wins,
                non_time_win=idx < max(0, prince_cand_wins - 2),
                cp_leak=cand_cp_leak_on_first if idx == 0 else 0,
                bankrupt_turns=cand_bankr,
                seat_dows=1 if idx < cand_dow_games else 0,
            )
        )
        # King paired
        rows.append(
            _make_game_row(
                arm="champion",
                difficulty="king",
                seed=seed,
                map_name=mp,
                official_win=idx < king_champ_wins,
                non_time_win=idx < max(0, king_champ_wins - 1),
                bankrupt_turns=champ_bankr + 4,
                seat_dows=0,
            )
        )
        rows.append(
            _make_game_row(
                arm="challenger",
                difficulty="king",
                seed=seed,
                map_name=mp,
                official_win=idx < king_cand_wins,
                non_time_win=idx < max(0, king_cand_wins - 1),
                bankrupt_turns=cand_bankr + 2,
                seat_dows=0,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 1. True Longest-Processing-Time (LPT) Job Ordering
# ---------------------------------------------------------------------------
def test_sort_jobs_lpt_deity_pangaea_first_to_prince_archipelago_last() -> None:
    diffs = ["prince", "king", "emperor", "immortal", "deity"]
    maps = ["Archipelago.lua", "Continents.lua", "Pangaea.lua"]
    unsorted_jobs: List[Dict[str, Any]] = []
    for d in diffs:
        for m in maps:
            unsorted_jobs.append({"difficulty": d, "map": m, "seed": 810002, "seat": 0, "arm": "challenger"})
            unsorted_jobs.append({"difficulty": d, "map": m, "seed": 810001, "seat": 0, "arm": "champion"})

    snapshot = list(unsorted_jobs)
    ordered = fc_eval.sort_jobs_lpt(unsorted_jobs)
    # Input list is never mutated
    assert unsorted_jobs == snapshot
    # Both fc_eval and fc_eval_fleet share the exact same LPT helper
    assert fleet.sort_jobs_lpt is fc_eval.sort_jobs_lpt
    assert fleet.sort_jobs_lpt(unsorted_jobs) == ordered

    expected_pairs = [
        ("deity", "Pangaea.lua"),
        ("deity", "Continents.lua"),
        ("deity", "Archipelago.lua"),
        ("immortal", "Pangaea.lua"),
        ("immortal", "Continents.lua"),
        ("immortal", "Archipelago.lua"),
        ("emperor", "Pangaea.lua"),
        ("emperor", "Continents.lua"),
        ("emperor", "Archipelago.lua"),
        ("king", "Pangaea.lua"),
        ("king", "Continents.lua"),
        ("king", "Archipelago.lua"),
        ("prince", "Pangaea.lua"),
        ("prince", "Continents.lua"),
        ("prince", "Archipelago.lua"),
    ]
    actual_pairs = [(j["difficulty"], j["map"]) for j in ordered]
    # Each (difficulty, map) has 2 jobs, ordered by seed ascending
    assert actual_pairs == [p for p in expected_pairs for _ in range(2)]
    assert ordered[0]["difficulty"] == "deity" and ordered[0]["map"] == "Pangaea.lua"
    assert ordered[-1]["difficulty"] == "prince" and ordered[-1]["map"] == "Archipelago.lua"

    # Aliases (FP, EMP, deity_100) normalize properly too
    alias_jobs = [
        {"difficulty": "FP", "map": "Archipelago.lua", "seed": 1},
        {"difficulty": "EMP", "map": "Continents.lua", "seed": 1},
        {"difficulty": "deity_100", "map": "Pangaea.lua", "seed": 1},
    ]
    alias_sorted = fc_eval.sort_jobs_lpt(alias_jobs)
    assert [j["difficulty"] for j in alias_sorted] == ["deity_100", "EMP", "FP"]


# ---------------------------------------------------------------------------
# 2. 2-Stage Futility Early-Stop (Zero Type-I Inflation)
# ---------------------------------------------------------------------------
def test_evaluate_stage1_futility_triggers_all_four_conditions_and_passes_clean() -> None:
    # Clean/winning Prince+King -> MUST NOT early-stop (passes to Stage 2)
    clean_rows = _make_clean_stage1_games()
    res_clean = fc_eval.evaluate_stage1_futility(clean_rows)
    assert res_clean["early_stop"] is False
    assert res_clean["verdict"] == "CONTINUE"
    assert res_clean["reasons"] == []
    assert res_clean["checks"]["cp_leak_triggered"] is False
    assert res_clean["checks"]["fair_prince_drop_triggered"] is False
    assert res_clean["checks"]["dow_explosion_triggered"] is False
    assert res_clean["checks"]["bankruptcy_explosion_triggered"] is False

    # (a) cp_leak > 0 -> immediate NO-PROMOTE early stop
    leak_rows = _make_clean_stage1_games(cand_cp_leak_on_first=1)
    res_leak = fc_eval.evaluate_stage1_futility(leak_rows)
    assert res_leak["early_stop"] is True
    assert res_leak["verdict"] == "NO-PROMOTE"
    assert res_leak["checks"]["cp_leak_triggered"] is True
    assert any(r.startswith("CP_LEAK_FAIL") for r in res_leak["reasons"])

    # (b) FAIR_PRINCE_DROP: small -2 drop does NOT false-kill under statistical futility (min_futility_prince_net=5),
    #     while genuine statistical futility (net <= -5: challenger 5/18 vs champion 10/18 = -27.78pp) DOES stop.
    small_drop_rows = _make_clean_stage1_games(prince_champ_wins=10, prince_cand_wins=8)
    res_small = fc_eval.evaluate_stage1_futility(small_drop_rows)
    assert res_small["early_stop"] is False
    assert res_small["checks"]["fair_prince_drop_triggered"] is False

    drop_rows = _make_clean_stage1_games(prince_champ_wins=10, prince_cand_wins=5)
    res_drop = fc_eval.evaluate_stage1_futility(drop_rows)
    assert res_drop["early_stop"] is True
    assert res_drop["verdict"] == "NO-PROMOTE"
    assert res_drop["checks"]["fair_prince_drop_triggered"] is True
    assert res_drop["checks"]["fair_delta_pp"] == pytest.approx(-27.78, abs=0.02)
    assert any(r.startswith("FAIR_PRINCE_DROP") for r in res_drop["reasons"])

    # (c) DOW_EXPLOSION: challenger > 0.12 (6/36 = 0.1667) when champion <= 0.06 (1/36 = 0.0278)
    dow_rows = _make_clean_stage1_games(champ_dow_games=1, cand_dow_games=6)
    res_dow = fc_eval.evaluate_stage1_futility(dow_rows)
    assert res_dow["early_stop"] is True
    assert res_dow["verdict"] == "NO-PROMOTE"
    assert res_dow["checks"]["dow_explosion_triggered"] is True
    assert res_dow["checks"]["challenger_dow_rate"] > 0.12
    assert res_dow["checks"]["champion_dow_rate"] <= 0.06
    assert any(r.startswith("DOW_EXPLOSION") for r in res_dow["reasons"])

    # Guard: if champion ALSO has dow_rate > 0.06 (e.g. 4/36 = 0.111), DOW_EXPLOSION must NOT fire
    both_dow_rows = _make_clean_stage1_games(champ_dow_games=4, cand_dow_games=6)
    res_both_dow = fc_eval.evaluate_stage1_futility(both_dow_rows)
    assert res_both_dow["checks"]["dow_explosion_triggered"] is False
    assert res_both_dow["early_stop"] is False

    # (d) BANKRUPTCY_EXPLOSION: bankrupt_delta_turns > +15.0 on Prince+King
    bankr_rows = _make_clean_stage1_games(champ_bankr=12, cand_bankr=32)  # delta ~ +19T > +15T
    res_bankr = fc_eval.evaluate_stage1_futility(bankr_rows)
    assert res_bankr["early_stop"] is True
    assert res_bankr["verdict"] == "NO-PROMOTE"
    assert res_bankr["checks"]["bankruptcy_explosion_triggered"] is True
    assert res_bankr["checks"]["bankrupt_delta_turns"] > 15.0
    assert any(r.startswith("BANKRUPTCY_EXPLOSION") for r in res_bankr["reasons"])


def test_fleet_two_stage_futility_early_stop_and_warm_stage2_merge_288_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"CVFC_CAND")
    champ.write_bytes(b"CVFC_CHAMP")

    # --- Case 1: Stage 1 triggers futility -> skips Stage 2 completely ---
    boot_calls_1: List[str] = []
    stage_calls_1: List[Tuple[str, str]] = []
    stopped_1: List[str] = []

    def fake_start_1(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        boot_calls_1.append(name)
        return {"name": name, "zone": zone, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "machine_type": "n2d-highcpu-128", "usable": True}

    def fake_shard_1(
        vm: Dict[str, Any],
        *,
        shard_idx: int,
        seed_start: int,
        n_seeds: int,
        out_dir: Path,
        difficulties_override: str = "",
        stage_label: str = "",
        **kwargs: Any,
    ) -> Path:
        stage_calls_1.append((stage_label, difficulties_override))
        # Trigger bankruptcy explosion (+20T) in Stage 1
        rows = _make_clean_stage1_games(n_seeds=n_seeds, seed_start=seed_start, champ_bankr=10, cand_bankr=32)
        p = out_dir / f"{stage_label}_shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start_1)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard_1)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (stopped_1.append(n) or True))

    out1 = tmp_path / "out_early_stop"
    rc1 = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king,emperor,deity",
            "--n-seeds", "18",
            "--vms", "2",
            "--no-claims",
            "--futility-early-stop",
            "--out-dir", str(out1),
        ]
    )
    assert rc1 == 0
    assert len(boot_calls_1) == 2
    assert len(stopped_1) == 2
    # ONLY stage1 shards ran; emperor/deity NEVER ran!
    assert all(lbl == "stage1" for lbl, _ in stage_calls_1)
    assert all("emperor" not in d and "deity" not in d for _, d in stage_calls_1)
    summary1 = json.loads((out1 / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary1["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert summary1["futility_early_stop"]["early_stop"] is True

    # --- Case 2: Stage 1 clears -> Stage 2 runs on ALREADY WARM VMs (zero second boot) & merges all 288 games ---
    boot_calls_2: List[str] = []
    stage_calls_2: List[Tuple[str, str]] = []

    def fake_start_2(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        boot_calls_2.append(name)
        return {"name": name, "zone": zone, "ip": "10.0.0.2", "remote_root": "/tmp/rr", "machine_type": "n2d-highcpu-128", "usable": True}

    def fake_shard_2(
        vm: Dict[str, Any],
        *,
        shard_idx: int,
        seed_start: int,
        n_seeds: int,
        out_dir: Path,
        difficulties_override: str = "",
        stage_label: str = "",
        **kwargs: Any,
    ) -> Path:
        stage_calls_2.append((stage_label, difficulties_override))
        diffs = [d.strip() for d in difficulties_override.split(",") if d.strip()]
        rows: List[Dict[str, Any]] = []
        for d in diffs:
            for i in range(n_seeds):
                s = seed_start + i
                for seat in (0, 1):
                    rows.append(_make_game_row(arm="champion", difficulty=d, seed=s, seat=seat, official_win=(i % 3 == 0), bankrupt_turns=15))
                    rows.append(_make_game_row(arm="challenger", difficulty=d, seed=s, seat=seat, official_win=(i % 2 == 0), non_time_win=(i % 2 == 0), bankrupt_turns=10))
        p = out_dir / f"{stage_label}_shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start_2)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard_2)

    out2 = tmp_path / "out_full_288"
    rc2 = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king,emperor,deity",
            "--mirror-seats",
            "--n-seeds", "18",
            "--vms", "2",
            "--no-claims",
            "--futility-early-stop",
            "--out-dir", str(out2),
        ]
    )
    assert rc2 == 0
    # Zero second boot: exactly 2 VMs booted once across BOTH stages!
    assert len(boot_calls_2) == 2
    assert [lbl for lbl, _ in stage_calls_2] == ["stage1", "stage1", "stage2", "stage2"]
    summary2 = json.loads((out2 / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary2["futility_early_stop"]["early_stop"] is False
    # 18 seeds * 2 seats * 2 arms * 4 difficulties = 288 games merged into standard eval_games.jsonl!
    assert summary2["total_games"] == 288
    merged_lines = (out2 / "eval_games.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(merged_lines) == 288
    assert set(summary2["challenger_summary"].keys()) == {"prince", "king", "emperor", "deity"}


def test_never_sets_civ5_stop_on_seat0_dead_in_eval_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_env: Dict[str, str] = {}

    def fake_run(cmd: List[str], *, env: Dict[str, str], **kwargs: Any) -> subprocess.CompletedProcess:
        captured_env.update(env)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setenv("CIV5_STOP_ON_SEAT0_DEAD", "1")
    monkeypatch.setattr(fc_eval.subprocess, "run", fake_run)

    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"db")
    job = {
        "arm": "challenger",
        "mode": "sealed",
        "checkpoint_label": "cand",
        "weights": "/tmp/cand.cvfc",
        "binary": "/tmp/fake_bin",
        "db_path": str(fake_db),
        "lua_flags": [],
        "map": "Pangaea.lua",
        "difficulty": "deity",
        "seed": 899501,
        "seat": 0,
        "turns": 360,
        "work_dir": str(tmp_path / "work"),
        "engine_hash": "abc",
        "db_hash": "def",
        "lua_hash": "ghi",
    }
    fc_eval.run_single_eval_game(job)
    assert "CIV5_STOP_ON_SEAT0_DEAD" not in captured_env


# ---------------------------------------------------------------------------
# 3. Zero-SMT Physical-Core Sizing
# ---------------------------------------------------------------------------
def test_physical_core_worker_calculation() -> None:
    # Backward compatibility: physical_cores=False keeps requested workers unchanged
    assert fleet.compute_vm_workers(96, physical_cores=False, machine_type="n2d-highcpu-128") == 96
    assert fleet.compute_vm_workers(96, physical_cores=False, machine_type="n2-highcpu-96") == 96

    # physical_cores=True caps to exact physical core counts
    assert fleet.compute_vm_workers(96, physical_cores=True, machine_type="n2d-highcpu-128") == 64
    assert fleet.compute_vm_workers(128, physical_cores=True, machine_type="n2d-highcpu-128") == 64
    assert fleet.compute_vm_workers(96, physical_cores=True, machine_type="n2-highcpu-96") == 48
    assert fleet.compute_vm_workers(64, physical_cores=True, machine_type="n2-highcpu-96") == 48

    # Also resolves via VM name when machine_type is omitted
    assert fleet.compute_vm_workers(96, physical_cores=True, vm_name="civ5-rl-train-1") == 64
    assert fleet.compute_vm_workers(96, physical_cores=True, vm_name="civ5-rl-big-c1") == 48

    # Never raises workers above requested_workers
    assert fleet.compute_vm_workers(32, physical_cores=True, machine_type="n2d-highcpu-128") == 32


# ---------------------------------------------------------------------------
# 4. Boot Resilience: Stockout Demotion, Fallback Backfill, 60s SSH Cap, Persistent Binary
# ---------------------------------------------------------------------------
def test_boot_resilience_demotes_big_w2_auto_backfills_and_caps_ssh_wait_60s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Chronic-stockout civ5-rl-big-w2 is demoted to the very end of candidate ordering
    ordered = fleet.order_candidate_vms(fleet.DEFAULT_FLEET, demote_stockout=True)
    assert len(ordered) == len(fleet.DEFAULT_FLEET)
    assert ordered[-1][0] == "civ5-rl-big-w2"
    assert fleet.DEFAULT_CANDIDATE_FLEET[-1][0] == "civ5-rl-big-w2"

    # 2. Persistent binary path is required; volatile /dev/shm paths are strictly banned
    assert all("/dev/shm" not in d for d in fleet.BINARY_FALLBACK_DIRS)
    with pytest.raises(ValueError, match="/dev/shm"):
        fleet.resolve_remote_binary_path(
            "/dev/shm/civ5_bin/civ5-headless-fc-pure-v22-avx2",
            persistent_dir_exists=True,
        )
    assert (
        fleet.resolve_remote_binary_path(fleet.DEFAULT_BIN, persistent_dir_exists=True)
        == fleet.DEFAULT_BIN
    )

    # 3. Auto-backfill skips stocked-out big-w2 / unreachable VM and promotes fallback VM cleanly
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()
    started_order: List[str] = []
    stopped_vms: List[str] = []

    def fake_start_stockout(name: str, zone: str, **kwargs: Any) -> Any:
        started_order.append(name)
        assert kwargs.get("ssh_boot_timeout_sec") == pytest.approx(60.0)
        # Simulate stockout on civ5-rl-exp2 and civ5-rl-big-w2
        if name in ("civ5-rl-exp2", "civ5-rl-big-w2"):
            return None
        return {
            "name": name,
            "zone": zone,
            "ip": "10.0.0.9",
            "remote_root": "/tmp/rr",
            "machine_type": fleet.VM_MACHINE_TYPES.get(name, "n2d-highcpu-128"),
            "usable": True,
        }

    def fake_shard_ok(vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, out_dir: Path, **kwargs: Any) -> Path:
        rows = _make_clean_stage1_games(n_seeds=n_seeds, seed_start=seed_start)
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start_stockout)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard_ok)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (stopped_vms.append(n) or True))

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")
    out_dir = tmp_path / "out_backfill"

    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince,king",
            "--n-seeds", "6",
            "--vms", "2",
            "--fallback-vms", "civ5-rl-big-w2,civ5-rl-big-w4",
            "--claims-dir", str(claims_dir),
            "--claim-owner", "backfill_test",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    # Primary tried train-1 (ok) + exp2 (stockout); fallback MUST try big-w4 BEFORE demoted big-w2!
    assert "civ5-rl-big-w4" in started_order
    assert "civ5-rl-big-w2" not in started_order
    # All started VMs (including backfill) unconditionally stopped and claims released
    assert set(stopped_vms) == set(started_order)
    assert coord.list_active_claims(claims_dir) == {}
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert sorted(summary["fleet_vms"]) == ["civ5-rl-big-w4", "civ5-rl-train-1"]


def test_ssh_boot_wait_strictly_capped_at_60s_and_persistent_binary_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")

    # 1. SSH boot wait is strictly capped at 60s default (verified with virtual monotonic clock — zero real wait)
    assert fleet.SSH_BOOT_TIMEOUT_SEC == 60.0
    fake_now = {"t": 1000.0}
    ssh_attempts = {"n": 0}

    def fake_monotonic() -> float:
        return fake_now["t"]

    def fake_sleep(dt: float) -> None:
        fake_now["t"] += dt

    def fake_subproc_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            fake_now["t"] += 1.0
            return subprocess.CompletedProcess(cmd, 0, stdout="10.0.0.5\tn2d-highcpu-128\n", stderr="")
        if cmd[0] == "ssh":
            ssh_attempts["n"] += 1
            fake_now["t"] += 15.0
            return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Connection refused")
        raise AssertionError(f"Unexpected subprocess command: {cmd}")

    monkeypatch.setattr(fleet.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(fleet.time, "sleep", fake_sleep)
    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc_run)

    res = fleet._start_and_prepare_vm(
        "civ5-rl-big-w2",
        "us-west2-a",
        binary=fleet.DEFAULT_BIN,
        checkpoint=ckpt,
        champion=None,
        run_id="ssh_cap_test",
    )
    elapsed_virtual = fake_now["t"] - 1000.0
    assert res is not None and res["usable"] is False
    # Capped right around 60s (never stalls for 200s!)
    assert 55.0 <= elapsed_virtual <= 75.0
    assert ssh_attempts["n"] <= 5

    # 2. Volatile /dev/shm/ binary path is rejected immediately before booting any VM,
    #    while persistent /home/guido/civ5-work/bin/ stages cleanly and checks RemoveIPC=no.
    with pytest.raises(ValueError, match="/dev/shm"):
        fleet._start_and_prepare_vm(
            "civ5-rl-big-c1",
            "us-central1-c",
            binary="/dev/shm/civ5_bin/civ5-headless-fc-pure-v22-avx2",
            checkpoint=ckpt,
            champion=None,
            run_id="ban_shm_bin_test",
        )

    scp_targets: List[str] = []
    ssh_cmds: List[str] = []

    def fake_subproc_persistent(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="10.0.0.8\tn2-highcpu-96\n", stderr="")
        if cmd[0] == "ssh":
            remote_script = cmd[-1]
            ssh_cmds.append(remote_script)
            if "NEED_BIN" in remote_script:
                return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "scp":
            scp_targets.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected subprocess command: {cmd}")

    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc_persistent)
    res_ok = fleet._start_and_prepare_vm(
        "civ5-rl-big-c1",
        "us-central1-c",
        binary=fleet.DEFAULT_BIN,
        checkpoint=ckpt,
        champion=None,
        run_id="persist_bin_test",
    )
    assert res_ok is not None and res_ok["usable"] is True
    assert res_ok["binary"] == fleet.DEFAULT_BIN
    assert res_ok["machine_type"] == "n2-highcpu-96"
    assert all("/dev/shm" not in t for t in scp_targets)
    assert any("99-civrl.conf" in c and "RemoveIPC=no" in c for c in ssh_cmds)


def test_express_mode_enables_physical_cores_futility_and_stockout_demotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"CVFC")
    champ.write_bytes(b"CVFC")

    seen_workers: List[Tuple[str, int]] = []
    started_vms: List[str] = []

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        started_vms.append(name)
        return {
            "name": name,
            "zone": zone,
            "ip": "10.0.0.10",
            "remote_root": "/tmp/rr",
            "machine_type": fleet.VM_MACHINE_TYPES.get(name, "n2d-highcpu-128"),
            "usable": True,
        }

    def fake_shard(
        vm: Dict[str, Any],
        *,
        shard_idx: int,
        seed_start: int,
        n_seeds: int,
        args: Any,
        out_dir: Path,
        stage_label: str = "",
        **kwargs: Any,
    ) -> Path:
        assert args.physical_cores is True
        assert args.futility_early_stop is True
        eff = fleet.compute_vm_workers(
            args.workers_per_vm,
            physical_cores=args.physical_cores,
            machine_type=vm.get("machine_type"),
            vm_name=vm.get("name"),
        )
        seen_workers.append((vm["name"], eff))
        # Trigger cp_leak futility so Stage 1 halts cleanly
        rows = _make_clean_stage1_games(n_seeds=n_seeds, seed_start=seed_start, cand_cp_leak_on_first=1)
        p = out_dir / f"{stage_label}_shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: True)

    out_dir = tmp_path / "out_express"
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king,emperor,deity",
            "--n-seeds", "12",
            "--vms", "4",
            "--no-claims",
            "--express",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    # Express mode demotes civ5-rl-big-w2 out of the top 4 VMs (selects train-1, exp2, exp4, big-w4)!
    assert "civ5-rl-big-w2" not in started_vms
    assert "civ5-rl-big-w4" in started_vms
    # All 4 are n2d-highcpu-128 -> capped at 64 physical cores instead of 96!
    assert all(w == 64 for _, w in seen_workers)
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert summary["futility_early_stop"]["early_stop"] is True


# ---------------------------------------------------------------------------
# 5. Eval Fleet Hardening: --dev-ladder, infra_error, rc=255 Retry, spot_health, /dev/shm Ban, fleet_overhead
# ---------------------------------------------------------------------------
def test_dev_ladder_cli_wiring_fc_eval_and_fc_eval_fleet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. fc_eval.py argparse & main() wire --dev-ladder -> evaluate_promotion_gate(dev_ladder=True)
    ap = fc_eval.build_arg_parser()
    assert ap.parse_args([]).dev_ladder is False
    assert ap.parse_args(["--dev-ladder"]).dev_ladder is True

    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"CVFC_CAND")
    champ.write_bytes(b"CVFC_CHAMP")
    monkeypatch.setattr(fc_eval, "ensure_cvfc_v1", lambda p, d: (p, {"exported_from_pt": False}))

    def fake_single_game(job: Dict[str, Any]) -> Dict[str, Any]:
        idx = int(job["seed"]) - 899501
        diff = str(job["difficulty"])
        arm = str(job["arm"])
        if diff == "prince":
            # Champion 10/18 vs Challenger 9/18 (-5.56pp 1-game slip)
            win = (idx < 10) if arm == "champion" else (idx < 9)
        else:
            # King: Champion 1/18 vs Challenger 9/18 (+8 net official wins, 0 non-time wins)
            win = (idx < 1) if arm == "champion" else (idx < 9)
        return _make_game_row(
            arm=arm,
            difficulty=diff,
            seed=int(job["seed"]),
            seat=int(job["seat"]),
            map_name=str(job["map"]),
            official_win=win,
            non_time_win=False,
            bankrupt_turns=18 if arm == "challenger" else 20,
        )

    monkeypatch.setattr(fc_eval, "run_single_eval_game", fake_single_game)

    out_legacy = tmp_path / "fc_eval_legacy"
    rc_leg = fc_eval.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king",
            "--target-difficulty", "king",
            "--seed-start", "899501",
            "--n-seeds", "18",
            "--out-dir", str(out_legacy),
        ]
    )
    assert rc_leg == 0
    s_leg = json.loads((out_legacy / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_leg["manifest"]["dev_ladder"] is False
    assert s_leg["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert s_leg["promotion_gate"]["checks"]["dev_ladder_mode"] is False

    out_ladder = tmp_path / "fc_eval_ladder"
    rc_lad = fc_eval.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king",
            "--target-difficulty", "king",
            "--seed-start", "899501",
            "--n-seeds", "18",
            "--dev-ladder",
            "--out-dir", str(out_ladder),
        ]
    )
    assert rc_lad == 0
    s_lad = json.loads((out_ladder / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_lad["manifest"]["dev_ladder"] is True
    assert s_lad["promotion_gate"]["verdict"] == "PROMOTE"
    assert s_lad["promotion_gate"]["checks"]["dev_ladder_mode"] is True
    assert s_lad["promotion_gate"]["checks"]["gate_metric"] == "official_win"
    assert s_lad["promotion_gate"]["checks"]["fair_noninferior"] is True

    # 2. fc_eval_fleet.py forwards --dev-ladder to remote _run_shard SSH cmd AND passes dev_ladder=True to gate
    captured_ssh_cmds: List[str] = []

    def fake_ssh_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[0] == "ssh":
            captured_ssh_cmds.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_ssh_run)
    monkeypatch.setattr(
        fleet,
        "_scp_from",
        lambda ip, rem, loc, **kw: loc.write_text("\n".join(
            json.dumps(_make_game_row(arm=arm, difficulty=diff, seed=seed))
            for seed in range(899501, 899507)
            for arm in ("champion", "challenger") for diff in ("prince", "king")
        ), encoding="utf-8"),
    )
    shard_args = type(
        "NS",
        (),
        {
            "mode": "sealed",
            "binary": fleet.DEFAULT_BIN,
            "db_path": fleet.DEFAULT_DB,
            "lua_root": fleet.DEFAULT_LUA,
            "tag": "ladtest",
            "difficulties": "prince,king",
            "maps": "Pangaea.lua",
            "turns": 360,
            "temp": 0.0,
            "feat_schema": 2,
            "workers_per_vm": 64,
            "physical_cores": True,
            "mirror_seats": False,
            "fast": False,
            "no_record_fct1": False,
            "sealed": False,
            "dev_ladder": True,
        },
    )()
    fleet._run_shard(
        {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.0.0.1", "remote_root": "/tmp/rr"},
        shard_idx=0,
        seed_start=899501,
        n_seeds=6,
        args=shard_args,
        checkpoint_name="cand.cvfc",
        champion_name="champ.cvfc",
        out_dir=tmp_path,
    )
    assert captured_ssh_cmds and "--dev-ladder" in captured_ssh_cmds[0]

    # End-to-end fleet.main --dev-ladder promotes cleanly
    monkeypatch.setattr(
        fleet,
        "_start_and_prepare_vm",
        lambda n, z, **kw: {"name": n, "zone": z, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "usable": True},
    )
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: True)

    def fake_fleet_shard(vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, args: Any, out_dir: Path, **kw: Any) -> Path:
        assert args.dev_ladder is True
        rows: List[Dict[str, Any]] = []
        for i in range(n_seeds):
            s = seed_start + i
            idx = s - 899501
            rows.append(_make_game_row(arm="champion", difficulty="prince", seed=s, official_win=(idx < 10), non_time_win=False, bankrupt_turns=20))
            rows.append(_make_game_row(arm="challenger", difficulty="prince", seed=s, official_win=(idx < 9), non_time_win=False, bankrupt_turns=18))
            rows.append(_make_game_row(arm="champion", difficulty="king", seed=s, official_win=(idx < 1), non_time_win=False, bankrupt_turns=25))
            rows.append(_make_game_row(arm="challenger", difficulty="king", seed=s, official_win=(idx < 9), non_time_win=False, bankrupt_turns=20))
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_run_shard", fake_fleet_shard)
    out_fleet = tmp_path / "fleet_dev_ladder"
    rc_fl = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince,king",
            "--target-difficulty", "king",
            "--seed-start", "899501",
            "--n-seeds", "18",
            "--vms", "2",
            "--no-claims",
            "--dev-ladder",
            "--out-dir", str(out_fleet),
        ]
    )
    assert rc_fl == 0
    s_fl = json.loads((out_fleet / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_fl["dev_ladder"] is True
    assert s_fl["promotion_gate"]["verdict"] == "PROMOTE"
    assert s_fl["promotion_gate"]["checks"]["dev_ladder_mode"] is True
    assert s_fl["promotion_gate"]["checks"]["gate_metric"] == "official_win"


def test_crashed_and_missing_audit_games_classified_as_infra_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "infra_error" in fc_eval.LOSS_CAUSES

    # Direct classify_loss_cause checks: rc != 0 NEVER mislabeled as early_cap_fall!
    for rc_bad in (-1, -9, 1, 139):
        row = {
            "rc": rc_bad,
            "official_win": False,
            "end_turn": 0,
            "cap_lost": True,
            "summary_valid": False,
            "cp_leak": -1,
            "snapshots": {"t150": {"alive": False}, "terminal": {"alive": False, "cities": 0}},
        }
        assert fc_eval.classify_loss_cause(row) == "infra_error"

    # Missing audit / cp_leak < 0 even with rc == 0 -> infra_error
    assert fc_eval.classify_loss_cause({"rc": 0, "cp_leak": -1, "official_win": False, "end_turn": 0}) == "infra_error"
    assert fc_eval.classify_loss_cause({"rc": 0, "missing_audit": True, "official_win": False, "end_turn": 50}) == "infra_error"

    # run_single_eval_game with non-zero binary crash (SIGSEGV rc=139) -> infra_error
    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"db")
    base_job = {
        "arm": "challenger",
        "mode": "sealed",
        "checkpoint_label": "cand",
        "weights": "/tmp/cand.cvfc",
        "binary": "/tmp/fake_bin",
        "db_path": str(fake_db),
        "lua_flags": [],
        "map": "Pangaea.lua",
        "difficulty": "deity",
        "seed": 899501,
        "seat": 0,
        "turns": 360,
        "work_dir": str(tmp_path / "work_crash"),
        "engine_hash": "abc",
        "db_hash": "def",
        "lua_hash": "ghi",
    }
    monkeypatch.setattr(
        fc_eval.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 139, stdout="", stderr="Segmentation fault"),
    )
    crash_row = fc_eval.run_single_eval_game(base_job)
    assert crash_row["rc"] == 139
    assert crash_row["loss_cause"] == "infra_error"
    assert crash_row["loss_cause"] != "early_cap_fall"

    # run_single_eval_game exception path (rc=-1, e.g. missing DB / OSError) -> infra_error
    bad_job = dict(base_job, db_path=str(tmp_path / "does_not_exist.db"))
    exc_row = fc_eval.run_single_eval_game(bad_job)
    assert exc_row["rc"] == -1
    assert exc_row["loss_cause"] == "infra_error"
    assert exc_row["loss_cause"] != "early_cap_fall"


def test_mid_run_rc255_spot_preemption_retries_once_onto_backfill_vm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()
    health_path = tmp_path / "spot_health.json"

    started_vms: List[str] = []
    stopped_vms: List[str] = []
    shard_attempts: List[Tuple[int, str]] = []

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        started_vms.append(name)
        return {
            "name": name,
            "zone": zone,
            "ip": f"10.0.0.{len(started_vms)}",
            "remote_root": "/tmp/rr",
            "machine_type": fleet.VM_MACHINE_TYPES.get(name, "n2d-highcpu-128"),
            "usable": True,
        }

    def fake_shard(
        vm: Dict[str, Any],
        *,
        shard_idx: int,
        seed_start: int,
        n_seeds: int,
        out_dir: Path,
        **kwargs: Any,
    ) -> Path:
        shard_attempts.append((shard_idx, vm["name"]))
        # Simulate mid-run Spot VM preemption (rc=255) on civ5-rl-exp2!
        if vm["name"] == "civ5-rl-exp2":
            raise fleet.ShardExecutionError(
                f"Shard {shard_idx} preempted on {vm['name']} (rc=255)",
                returncode=255,
                shard_idx=shard_idx,
                vm_name=vm["name"],
            )
        rows = [
            _make_game_row(arm="challenger", difficulty="prince", seed=seed_start + i, official_win=True)
            for i in range(n_seeds)
        ]
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (stopped_vms.append(n) or True))

    out_dir = tmp_path / "out_preempt"
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince",
            "--n-seeds", "6",
            "--vms", "2",
            "--claims-dir", str(claims_dir),
            "--claim-owner", "preempt_test",
            "--spot-health-path", str(health_path),
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    # civ5-rl-exp2 was preempted (rc=255), cleanly retired, and shard re-dispatched ONCE onto civ5-rl-exp4!
    assert "civ5-rl-exp4" in started_vms
    assert set(stopped_vms) == {"civ5-rl-train-1", "civ5-rl-exp2", "civ5-rl-exp4"}
    assert coord.list_active_claims(claims_dir) == {}
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["total_games"] == 6
    assert sorted(summary["fleet_vms"]) == ["civ5-rl-exp4", "civ5-rl-train-1"]
    ov = summary["fleet_overhead"]
    assert ov["preempt_retries"] == 1
    assert "civ5-rl-exp2" in ov["failed_vms"]
    # Spot health logged the preemption failure on civ5-rl-exp2
    health = fleet.load_spot_health(health_path)
    assert health["civ5-rl-exp2"]["fail"] >= 1
    assert health["civ5-rl-exp2"]["fail_rate"] >= 0.30

    # Verify retry happens strictly ONCE (if replacement ALSO fails with rc=255, raises instead of looping!)
    retry_attempts: List[str] = []

    def always_preempt(vm: Dict[str, Any], *, shard_idx: int, **kwargs: Any) -> Path:
        retry_attempts.append(vm["name"])
        raise fleet.ShardExecutionError("preempted", returncode=255, shard_idx=shard_idx, vm_name=vm["name"])

    monkeypatch.setattr(fleet, "_run_shard", always_preempt)
    with pytest.raises(fleet.ShardExecutionError):
        fleet.main(
            [
                "--mode", "sealed",
                "--checkpoint", str(ckpt),
                "--difficulties", "prince",
                "--n-seeds", "3",
                "--vms", "1",
                "--no-claims",
                "--spot-health-path", str(tmp_path / "spot_health_once.json"),
                "--out-dir", str(tmp_path / "out_preempt_twice"),
            ]
        )
    # 1 initial attempt + 1 retry = 2 total attempts (never infinite loop!)
    assert len(retry_attempts) == 2


def test_spot_health_rolling_demotion_at_30pct_threshold(tmp_path: Path) -> None:
    hp = tmp_path / "spot_health.json"
    assert fleet.load_spot_health(hp) == {}

    # civ5-rl-train-1: 2/10 failures (20% < 30%) -> stays healthy
    for i in range(10):
        fleet.record_spot_event(hp, "civ5-rl-train-1", ok=(i >= 2))
    # civ5-rl-exp2: 3/10 failures (30% >= 30%) -> MUST be auto-demoted!
    for i in range(10):
        fleet.record_spot_event(hp, "civ5-rl-exp2", ok=(i >= 3))
    # civ5-rl-exp4: 5/10 failures (50% >= 30%) -> MUST be auto-demoted AFTER exp2!
    for i in range(10):
        fleet.record_spot_event(hp, "civ5-rl-exp4", ok=(i >= 5))

    loaded = fleet.load_spot_health(hp)
    assert loaded["civ5-rl-train-1"]["fail_rate"] == pytest.approx(0.20)
    assert loaded["civ5-rl-exp2"]["fail_rate"] == pytest.approx(0.30)
    assert loaded["civ5-rl-exp4"]["fail_rate"] == pytest.approx(0.50)

    ordered = fleet.order_candidate_vms(fleet.DEFAULT_FLEET, spot_health_path=hp)
    names = [n for n, _z in ordered]
    # train-1 (20% fail) stays #1
    assert names[0] == "civ5-rl-train-1"
    # big-w4 (0% fail) promoted ahead of demoted exp2 (30%) & exp4 (50%)
    assert names.index("civ5-rl-big-w4") < names.index("civ5-rl-exp2")
    assert names.index("civ5-rl-exp2") < names.index("civ5-rl-exp4")
    # Chronic-stockout civ5-rl-big-w2 stays demoted at the very end by default
    assert names[-1] == "civ5-rl-big-w2"

    # select_and_claim_vms uses spot_health_path and demotes by default
    selected, _, _ = fleet.select_and_claim_vms(
        fleet=fleet.DEFAULT_FLEET,
        vms=2,
        use_claims=False,
        spot_health_path=hp,
    )
    assert [n for n, _z in selected] == ["civ5-rl-train-1", "civ5-rl-big-w4"]


def test_dev_shm_binary_rejected_in_cli_and_remove_ipc_helper(tmp_path: Path) -> None:
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")

    assert all("/dev/shm" not in d for d in fleet.BINARY_FALLBACK_DIRS)
    for bad_bin in ("/dev/shm/civ5-headless", "/dev/shm/civ5_bin/civ5-headless-fc-pure-v22-avx2", "/dev/shm"):
        with pytest.raises(ValueError, match="/dev/shm"):
            fleet.validate_binary_path(bad_bin)
        with pytest.raises(ValueError, match="/dev/shm"):
            fleet.main(
                [
                    "--checkpoint", str(ckpt),
                    "--binary", bad_bin,
                    "--no-claims",
                    "--out-dir", str(tmp_path / "out_bad_bin"),
                ]
            )

    cmd = fleet.ensure_remove_ipc_disabled_cmd()
    assert "/etc/systemd/logind.conf.d/99-civrl.conf" in cmd
    assert "RemoveIPC=no" in cmd
    assert "sudo -n" in cmd
    assert "|| true" in cmd


def test_fleet_overhead_telemetry_fields_and_eval_summary_emission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Exact math check on compute_fleet_overhead
    ov = fleet.compute_fleet_overhead(
        requested_vms=3,
        ready_vms=2,
        boot_s=40.0,
        shard_durations=[100.0, 140.0],
        wall_s=200.0,
        failed_vms=["civ5-rl-exp2", "civ5-rl-exp2"],
        preempt_retries=1,
        active_shards=2,
    )
    required_keys = {
        "requested_vms",
        "ready_vms",
        "boot_s",
        "shard_s_min",
        "shard_s_mean",
        "shard_s_max",
        "wall_s",
        "waste_frac",
        "failed_vms",
        "preempt_retries",
    }
    assert set(ov.keys()) == required_keys
    assert ov["requested_vms"] == 3
    assert ov["ready_vms"] == 2
    assert ov["boot_s"] == pytest.approx(40.0)
    assert ov["shard_s_min"] == pytest.approx(100.0)
    assert ov["shard_s_mean"] == pytest.approx(120.0)
    assert ov["shard_s_max"] == pytest.approx(140.0)
    assert ov["wall_s"] == pytest.approx(200.0)
    # useful = 240 VM-s out of 2 * 200 = 400 VM-s -> waste = 0.40
    assert ov["waste_frac"] == pytest.approx(0.40)
    assert ov["failed_vms"] == ["civ5-rl-exp2"]
    assert ov["preempt_retries"] == 1

    # 2. End-to-end eval_summary.json emitted by fleet.main contains all 10 fleet_overhead keys
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")
    monkeypatch.setattr(
        fleet,
        "_start_and_prepare_vm",
        lambda n, z, **kw: None if n == "civ5-rl-exp2" else {"name": n, "zone": z, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "usable": True},
    )
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: True)

    def fake_shard(vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, out_dir: Path, **kw: Any) -> Path:
        rows = [_make_game_row(arm="challenger", difficulty="prince", seed=seed_start + i, official_win=True) for i in range(n_seeds)]
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    out_dir = tmp_path / "out_ov"
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince",
            "--n-seeds", "6",
            "--vms", "2",
            "--no-claims",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert "fleet_overhead" in summary
    emitted = summary["fleet_overhead"]
    assert required_keys.issubset(set(emitted.keys()))
    assert emitted["requested_vms"] == 2
    assert emitted["ready_vms"] == 1
    assert emitted["failed_vms"] == ["civ5-rl-exp2"]
    assert emitted["preempt_retries"] == 0
    assert 0.0 <= emitted["waste_frac"] <= 1.0


# ---------------------------------------------------------------------------
# 6. Strictly Zero-Torch Imports
# ---------------------------------------------------------------------------
def test_zero_torch_imports_for_fc_eval_and_fc_eval_fleet() -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import fc_eval, fc_eval_fleet; "
        "fc_eval.sort_jobs_lpt([{'difficulty': 'prince', 'map': 'Archipelago.lua'}, {'difficulty': 'deity', 'map': 'Pangaea.lua'}]); "
        "fc_eval.evaluate_stage1_futility([]); "
        "assert fc_eval.classify_loss_cause({'rc': -1}) == 'infra_error'; "
        "fc_eval_fleet.compute_vm_workers(96, physical_cores=True, machine_type='n2d-highcpu-128'); "
        "fc_eval_fleet.order_candidate_vms(spot_health={}); "
        "fc_eval_fleet.validate_binary_path(fc_eval_fleet.DEFAULT_BIN); "
        "fc_eval_fleet.ensure_remove_ipc_disabled_cmd(); "
        "fc_eval_fleet.compute_fleet_overhead(requested_vms=2, ready_vms=2, boot_s=10.0, shard_durations=[50.0, 60.0], wall_s=70.0); "
        "assert 'torch' not in sys.modules, f'Unexpected torch import: {[m for m in sys.modules if m.startswith(\"torch\")]}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Zero-torch check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 7. P0 Slow-Creep Fix: Remote `/tmp/fc_fleet_<run_id>` Cleanup in `finally:`
#    + `gcloud` Stop Concurrency Cap
# ---------------------------------------------------------------------------
def test_cleanup_remote_run_dir_guards_paths_and_runs_in_finally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct helper tests: refuses unsafe paths and cleans valid `/tmp/fc_fleet_<run_id>`
    ssh_cmds: List[Tuple[List[str], float]] = []

    def fake_subproc(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ssh_cmds.append((list(cmd), float(kwargs.get("timeout", 0.0))))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc)

    for unsafe in ("/", "/tmp", "/tmp/rr", "/home/guido/civ5-work", "/tmp/fc_fleet_"):
        assert fleet._cleanup_remote_run_dir({"name": "vm1", "ip": "10.0.0.1", "remote_root": unsafe}) is False
    assert ssh_cmds == []

    ok = fleet._cleanup_remote_run_dir(
        {"name": "vm1", "ip": "10.0.0.1", "remote_root": "/tmp/fc_fleet_12345_99"},
        timeout=12.0,
    )
    assert ok is True
    assert len(ssh_cmds) == 1
    assert ssh_cmds[0][0][0] == "ssh"
    assert "rm -rf -- /tmp/fc_fleet_12345_99" in ssh_cmds[0][0][-1]
    assert ssh_cmds[0][1] == pytest.approx(12.0)

    # Non-fatal on SSH timeout
    def raise_timeout(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)

    monkeypatch.setattr(fleet.subprocess, "run", raise_timeout)
    assert (
        fleet._cleanup_remote_run_dir(
            {"name": "vm1", "ip": "10.0.0.1", "remote_root": "/tmp/fc_fleet_timeout_test"},
            timeout=5.0,
        )
        is False
    )

    # 2. End-to-end fleet.main cleans `/tmp/fc_fleet_<run_id>` in `finally:` BEFORE stopping VMs
    #    (verified on BOTH clean completion AND shard failure!)
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")

    events: List[Tuple[str, str]] = []
    seen_cleanup_cmds: List[str] = []

    def fake_subproc_e2e(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ssh" and "rm -rf -- /tmp/fc_fleet_" in cmd[-1]:
            seen_cleanup_cmds.append(cmd[-1])
            events.append(("cleanup", cmd[-1]))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_start(name: str, zone: str, *, run_id: str, **kwargs: Any) -> Dict[str, Any]:
        return {
            "name": name,
            "zone": zone,
            "ip": f"10.0.1.{1 if 'train' in name else 2}",
            "remote_root": f"/tmp/fc_fleet_{run_id}",
            "machine_type": "n2d-highcpu-128",
            "usable": True,
        }

    def fake_shard_ok(vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, out_dir: Path, **kw: Any) -> Path:
        rows = [_make_game_row(arm="challenger", difficulty="prince", seed=seed_start + i, official_win=True) for i in range(n_seeds)]
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc_e2e)
    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard_ok)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (events.append(("stop", n)) or True))

    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince",
            "--n-seeds", "6",
            "--vms", "2",
            "--no-claims",
            "--out-dir", str(tmp_path / "out_cleanup_ok"),
        ]
    )
    assert rc == 0
    assert len(seen_cleanup_cmds) == 2
    assert all("rm -rf -- /tmp/fc_fleet_" in c for c in seen_cleanup_cmds)
    # Every remote cleanup ran BEFORE VM stop!
    cleanup_indices = [i for i, (kind, _) in enumerate(events) if kind == "cleanup"]
    stop_indices = [i for i, (kind, _) in enumerate(events) if kind == "stop"]
    assert cleanup_indices and stop_indices
    assert max(cleanup_indices) < min(stop_indices)

    # Also cleans remote `/tmp/fc_fleet_<run_id>` in `finally:` when a shard raises an exception!
    seen_cleanup_cmds.clear()
    events.clear()
    monkeypatch.setattr(
        fleet,
        "_run_shard",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom_shard")),
    )
    with pytest.raises(RuntimeError, match="boom_shard"):
        fleet.main(
            [
                "--mode", "sealed",
                "--checkpoint", str(ckpt),
                "--difficulties", "prince",
                "--n-seeds", "6",
                "--vms", "2",
                "--no-claims",
                "--out-dir", str(tmp_path / "out_cleanup_err"),
            ]
        )
    assert len(seen_cleanup_cmds) == 2


def test_eval_fleet_gcloud_stop_concurrency_capped_at_6(monkeypatch: pytest.MonkeyPatch) -> None:
    assert fleet.GCLOUD_STOP_MAX_WORKERS == 6
    lock = threading.Lock()
    in_flight = {"cur": 0, "max": 0}

    def slow_stop(name: str, zone: str) -> bool:
        with lock:
            in_flight["cur"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["cur"])
        time.sleep(0.03)
        with lock:
            in_flight["cur"] -= 1
        return True

    monkeypatch.setattr(fleet, "_stop_vm", slow_stop)
    vms = [(f"vm-{i}", "us-central1-a") for i in range(12)]
    stopped, failed = fleet._stop_vms_checked(vms)
    assert len(stopped) == 12
    assert failed == []
    assert in_flight["max"] <= 6


def test_eval_fleet_v25_engine_env_forwarding_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    v25_env = {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
    }
    for k, v in v25_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIV5_STOP_ON_SEAT0_DEAD", raising=False)

    assert fleet.collect_forwarded_engine_env() == v25_env

    # Verify _run_shard forwards all 5 v25 env vars over SSH and unsets CIV5_STOP_ON_SEAT0_DEAD
    seen_remote_cmds: List[str] = []

    def fake_subproc(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_remote_cmds.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc)
    monkeypatch.setattr(
        fleet,
        "_scp_from",
        lambda ip, rp, lp, **kw: lp.write_text(
            "\n".join(
                json.dumps(dict(_make_game_row(arm=arm, difficulty=diff, seed=912401 + i,
                                               map_name=fleet.fc_eval.MAPS_DEFAULT[i % 3], official_win=True),
                                engine_env=v25_env))
                for i in range(9) for arm in ("champion", "challenger") for diff in ("prince", "king")
            ),
            encoding="utf-8",
        ),
    )

    out_dir = tmp_path / "out_v25"
    out_dir.mkdir()
    ns = fleet.argparse.Namespace(
        mode="sealed",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25-avx2",
        db_path=fleet.DEFAULT_DB,
        lua_root=fleet.DEFAULT_LUA,
        tag="test_v25",
        difficulties="prince,king",
        maps="Pangaea.lua,Continents.lua,Archipelago.lua",
        turns=360,
        temp=0.0,
        feat_schema=2,
        workers_per_vm=96,
        physical_cores=True,
        mirror_seats=False,
        fast=False,
        no_record_fct1=False,
        sealed=True,
        dev_ladder=True,
        gate_metric="official_win",
        target_difficulty="",
        max_fair_drop_pp=None,
        max_bankrupt_delta_turns=15.0,
    )
    shard_p = fleet._run_shard(
        {"name": "civ5-rl-exp4", "ip": "10.0.0.2", "remote_root": "/tmp/fc_fleet_1", "machine_type": "n2d-highcpu-128"},
        shard_idx=0,
        seed_start=912401,
        n_seeds=9,
        args=ns,
        checkpoint_name="cand.cvfc",
        champion_name="champ.cvfc",
        out_dir=out_dir,
    )
    assert len(seen_remote_cmds) == 1
    rcmd = seen_remote_cmds[0]
    assert "unset CIV5_STOP_ON_SEAT0_DEAD" in rcmd
    for k, v in v25_env.items():
        assert f"{k}={v}" in rcmd

    # Verify merge_and_summarize emits record_fct1, engine_env, engine_env_verified, and eval_waste_frac
    ov = fleet.compute_fleet_overhead(requested_vms=4, ready_vms=4, boot_s=30.0, shard_durations=[100.0] * 4, wall_s=130.0)
    payload = fleet.merge_and_summarize(
        [shard_p], out_dir=out_dir, args=ns, wall_s=130.0, fleet_used=["civ5-rl-exp4"], fleet_overhead=ov
    )
    assert payload["record_fct1"] is True
    assert payload["engine_env"] == v25_env
    assert payload["engine_env_verified"] is True
    assert payload["eval_waste_frac"] == ov["waste_frac"]

    # Verify --dry-run succeeds with ZERO VM boot/claim calls
    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"CVFC")
    champ.write_bytes(b"CVFC")
    monkeypatch.setattr(fleet, "_start_and_prepare_vm", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no boot in dry-run")))
    capsys.readouterr()
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--sealed",
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--binary", "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25-avx2",
            "--difficulties", "prince,king,emperor,deity",
            "--seed-start", "912401",
            "--n-seeds", "36",
            "--vms", "4",
            "--physical-cores",
            "--futility-early-stop",
            "--dev-ladder",
            "--gate-metric", "official_win",
            "--fallback-vms", "auto",
            "--strict-zero-leak",
            "--dry-run",
            "--out-dir", str(tmp_path / "dry_out"),
        ]
    )
    assert rc == 0
    dry_json = json.loads(capsys.readouterr().out)
    assert dry_json["dry_run"] is True
    assert dry_json["engine_env"] == v25_env
    assert dry_json["stop_on_seat0_dead_off"] is True
    assert dry_json["chunks"] == [[912401, 9], [912410, 9], [912419, 9], [912428, 9]]

    # Verify CIV5_STOP_ON_SEAT0_DEAD=1 is strictly refused on sealed virgin gates
    monkeypatch.setenv("CIV5_STOP_ON_SEAT0_DEAD", "1")
    with pytest.raises(ValueError, match="CIV5_STOP_ON_SEAT0_DEAD"):
        fleet.main(
            [
                "--mode", "sealed",
                "--sealed",
                "--checkpoint", str(ckpt),
                "--dry-run",
                "--out-dir", str(tmp_path / "dry_bad"),
            ]
        )


def test_paired_seed_batch_grouping_and_mathematical_futility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify complete paired-seed batching and exact zero-Type-I-error mathematical futility."""
    # 1. Batch grouping never splits a (seed, seat) pair and keeps LPT order inside each batch
    jobs = []
    for arm in ("challenger", "champion"):
        for diff in ("prince", "king"):
            for i, seed in enumerate(range(101, 113)):
                jobs.append({
                    "arm": arm,
                    "difficulty": diff,
                    "seed": seed,
                    "seat": 0,
                    "map": ("Pangaea.lua", "Continents.lua", "Archipelago.lua")[i % 3],
                })
    batches = fc_eval.group_jobs_into_paired_seed_batches(jobs, batch_size=6)
    assert len(batches) == 2
    assert sum(len(b) for b in batches) == len(jobs)
    for b in batches:
        seeds_in_batch = {j["seed"] for j in b}
        assert len(seeds_in_batch) == 6
        # Every (seed, diff) has both challenger and champion in the same batch
        for s in seeds_in_batch:
            for d in ("prince", "king"):
                arms_here = {j["arm"] for j in b if j["seed"] == s and j["difficulty"] == d}
                assert arms_here == {"challenger", "champion"}
        # LPT inside batch: king precedes prince
        first_prince = next(i for i, j in enumerate(b) if j["difficulty"] == "prince")
        last_king = max(i for i, j in enumerate(b) if j["difficulty"] == "king")
        assert last_king < first_prince

    # 2. Exact Fair Prince boundary check (36 total Prince pairs, max_fair_drop_pp=5.0 => net >= -1 passes)
    # 34 completed pairs with net=-3 (3 wins vs 6 wins) and 2 remaining -> optimistic net=-1 (-2.78% >= -5.0%): CONTINUE!
    c_rows_cont = [
        _make_game_row(arm="challenger", difficulty="prince", seed=200 + i, official_win=(i < 3))
        for i in range(34)
    ]
    h_rows_cont = [
        _make_game_row(arm="champion", difficulty="prince", seed=200 + i, official_win=(i < 6))
        for i in range(34)
    ]
    res_cont = fc_eval.evaluate_paired_batch_mathematical_futility(
        c_rows_cont,
        h_rows_cont,
        remaining_pairs_by_diff={"prince": 2, "king": 36},
        gate_metric="official_win",
        max_fair_drop_pp=5.0,
        dev_ladder=True,
    )
    assert res_cont["early_stop"] is False
    assert res_cont["checks"]["fair_impossible"] is False
    assert res_cont["checks"]["max_possible_fair_delta_pp"] == pytest.approx(-2.78, abs=0.02)

    # 34 completed pairs with net=-4 (2 wins vs 6 wins) and 2 remaining -> optimistic net=-2 (-5.56% < -5.0%): EARLY-STOP!
    c_rows_stop = [
        _make_game_row(arm="challenger", difficulty="prince", seed=200 + i, official_win=(i < 2))
        for i in range(34)
    ]
    res_stop = fc_eval.evaluate_paired_batch_mathematical_futility(
        c_rows_stop,
        h_rows_cont,
        remaining_pairs_by_diff={"prince": 2, "king": 36},
        gate_metric="official_win",
        max_fair_drop_pp=5.0,
        dev_ladder=True,
    )
    assert res_stop["early_stop"] is True
    assert res_stop["checks"]["fair_impossible"] is True
    assert any("MATH_FUTILE_FAIR_PRINCE" in r for r in res_stop["reasons"])

    # 3. Any cp_leak > 0 triggers immediate irreversible futility regardless of remaining pairs
    c_leak = [_make_game_row(arm="challenger", difficulty="prince", seed=300, official_win=True, cp_leak=1)]
    h_leak = [_make_game_row(arm="champion", difficulty="prince", seed=300, official_win=False, cp_leak=0)]
    res_leak = fc_eval.evaluate_paired_batch_mathematical_futility(
        c_leak,
        h_leak,
        remaining_pairs_by_diff={"prince": 35},
        gate_metric="official_win",
    )
    assert res_leak["early_stop"] is True
    assert res_leak["checks"]["cp_leak_impossible"] is True

    # 4. End-to-end fc_eval.main --paired-batch-futility stops launching batches once mathematically futile
    fake_bin = tmp_path / "civ5-headless"
    fake_bin.write_bytes(b"ELF")
    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"SQLITE")
    fake_lua = tmp_path / "lua"
    fake_lua.mkdir()
    (fake_lua / "init.lua").write_text("-- ok\n", encoding="utf-8")
    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"CVFC")
    champ.write_bytes(b"CVFC")

    monkeypatch.setattr(fc_eval, "ensure_cvfc_v1", lambda p, d: (p, {"source": "cvfc"}))
    launched_seeds: List[int] = []

    def fake_run_game(job: Dict[str, Any]) -> Dict[str, Any]:
        launched_seeds.append(int(job["seed"]))
        # Batch 1 (seeds 720001..720006): 3 champion-only wins + 3 ties (n01=0, n10=3, rem=12 => opt 12 vs 3 has ci_lo > 0 -> CONTINUE)
        # Batch 2 (seeds 720007..720012): 6 champion-only wins (n01=0, n10=9, rem=6 => opt_net=-3 < 2 & max_fair=-16.7% -> STOP!)
        is_cand = job["arm"] == "challenger"
        seed = int(job["seed"])
        if seed <= 720003:
            won = False  # tie (both lose)
        else:
            won = (not is_cand)  # champion-only win
        row = _make_game_row(
            arm=job["arm"],
            difficulty=job["difficulty"],
            seed=seed,
            official_win=won,
            non_time_win=won,
            cp_leak=0,
        )
        row["map"] = job["map"]
        row["seat"] = int(job["seat"])
        row["mode"] = job["mode"]
        row["checkpoint"] = job["checkpoint_label"]
        row["engine_hash"] = job["engine_hash"]
        row["db_hash"] = job["db_hash"]
        row["lua_hash"] = job["lua_hash"]
        row["summary_valid"] = True
        row["official_ended"] = True
        row["time_win"] = False
        row["rival_win"] = (not won)
        row["victory_type"] = "SPACE"
        row["end_turn"] = 280
        row["zero_wonder_vts_rank"] = 1 if won else 4
        row["score_rank"] = 1 if won else 4
        row["t100_cities"] = 3
        row["t100_workers"] = 3
        row["t200_cities"] = 4
        row["t200_sci"] = 120
        row["unhappy_turns"] = 0
        row["ss_launched"] = won
        row["loss_cause"] = "win" if won else "rival_victory"
        return row

    monkeypatch.setattr(fc_eval, "run_single_eval_game", fake_run_game)
    out_dir = tmp_path / "batch_futile_out"
    rc = fc_eval.main(
        [
            "--mode", "sealed",
            "--binary", str(fake_bin),
            "--db-path", str(fake_db),
            "--lua-root", str(fake_lua),
            "--checkpoint", str(ckpt),
            "--champion", str(champ),
            "--difficulties", "prince",
            "--seed-start", "720001",
            "--n-seeds", "18",
            "--workers", "12",
            "--paired-batch-futility",
            "--paired-batch-size", "6",
            "--gate-metric", "official_win",
            "--dev-ladder",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    # Batch 1 (6 seeds = 12 games): n01=0, n10=3, rem=12 => optimistic 12 vs 3 still passes -> continues to batch 2.
    # Batch 2 (12 seeds = 24 games): n01=0, n10=9, rem=6 => optimistic net=-3 < 2 & Fair=-16.7% < -10% -> STOPS before batch 3!
    assert len(launched_seeds) == 24
    summ = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summ["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert summ["promotion_gate"]["mathematical_futility_early_stop"] is True
    assert summ["mathematical_futility"]["early_stop"] is True
    assert summ["mathematical_futility"]["stopped_after_batch"] == 2
    assert summ["mathematical_futility"]["games_skipped"] == 12


def test_named_comma_separated_vms_computes_fleet_overhead_without_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comma-separated `--vms` must pass parsed integer `eff_vms_cnt` to `compute_fleet_overhead` (no ValueError)."""
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC")
    booted: List[str] = []
    stopped: List[str] = []

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        booted.append(name)
        return {
            "name": name,
            "zone": zone,
            "ip": "10.0.0.42",
            "remote_root": "/tmp/rr",
            "machine_type": fleet.VM_MACHINE_TYPES.get(name, "n2d-highcpu-128"),
            "usable": True,
        }

    def fake_shard(
        vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, out_dir: Path, **kwargs: Any
    ) -> Path:
        rows = [
            _make_game_row(arm="challenger", difficulty="prince", seed=seed_start + i, official_win=True)
            for i in range(n_seeds)
        ]
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (stopped.append(n) or True))

    out_dir = tmp_path / "out_named_vms"
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince",
            "--n-seeds", "6",
            "--vms", "civ5-rl-train-1,civ5-rl-exp2",
            "--no-claims",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    assert sorted(booted) == ["civ5-rl-exp2", "civ5-rl-train-1"]
    assert sorted(stopped) == ["civ5-rl-exp2", "civ5-rl-train-1"]
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["fleet_overhead"]["requested_vms"] == 2
    assert summary["fleet_overhead"]["ready_vms"] == 2
    assert sorted(summary["fleet_vms"]) == ["civ5-rl-exp2", "civ5-rl-train-1"]


def test_p0_3_global_seed_start_preserves_exact_map_rotation_across_1_3_9_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any shard split (1, 3, or 9 shards) with `--global-seed-start` produces the exact same `(seed, map)` panel."""
    fake_bin = tmp_path / "civ5-headless"
    fake_bin.write_bytes(b"ELF")
    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"SQLITE")
    fake_lua = tmp_path / "lua"
    fake_lua.mkdir()
    (fake_lua / "init.lua").write_text("-- ok\n", encoding="utf-8")
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC_SHARD_MAP_TEST")
    monkeypatch.setattr(fc_eval, "ensure_cvfc_v1", lambda p, d: (p, {"source": "cvfc"}))

    def _run_sharded(n_shards: int) -> Dict[Tuple[int, str], str]:
        chunks = fleet.partition_seeds(940001, 9, n_shards, align=3)
        panel: Dict[Tuple[int, str], str] = {}

        def fake_game(job: Dict[str, Any]) -> Dict[str, Any]:
            panel[(int(job["seed"]), str(job["difficulty"]))] = str(job["map"])
            return _make_game_row(
                arm=job["arm"],
                difficulty=job["difficulty"],
                seed=int(job["seed"]),
                map_name=str(job["map"]),
                official_win=True,
            )

        monkeypatch.setattr(fc_eval, "run_single_eval_game", fake_game)
        for idx, (s0, cnt) in enumerate(chunks):
            rc = fc_eval.main(
                [
                    "--mode", "sealed",
                    "--binary", str(fake_bin),
                    "--db-path", str(fake_db),
                    "--lua-root", str(fake_lua),
                    "--checkpoint", str(ckpt),
                    "--difficulties", "prince,king",
                    "--maps", "Pangaea.lua,Continents.lua,Archipelago.lua",
                    "--seed-start", str(s0),
                    "--global-seed-start", "940001",
                    "--n-seeds", str(cnt),
                    "--workers", "2",
                    "--shard-only",
                    "--out-dir", str(tmp_path / f"sh_{n_shards}_{idx}"),
                ]
            )
            assert rc == 0
        return panel

    p1 = _run_sharded(1)
    p3 = _run_sharded(3)
    p9 = _run_sharded(9)
    assert p1 == p3 == p9
    # Verify balanced 3/3/3 map distribution on prince (zero 100%-Pangaea collapse!)
    prince_maps = [mp for (_s, d), mp in p9.items() if d == "prince"]
    assert prince_maps.count("Pangaea.lua") == 3
    assert prince_maps.count("Continents.lua") == 3
    assert prince_maps.count("Archipelago.lua") == 3

    # Verify _run_shard forwards --global-seed-start <args.seed_start> to remote fc_eval.py
    seen_cmds: List[str] = []

    def fake_subproc(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        seen_cmds.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_subproc)
    monkeypatch.setattr(
        fleet,
        "_scp_from",
        lambda ip, rp, lp, **kw: lp.write_text(
            json.dumps(_make_game_row(arm="challenger", difficulty="prince", seed=940005, map_name="Continents.lua")) + "\n",
            encoding="utf-8",
        ),
    )
    ns = fleet.argparse.Namespace(
        mode="sealed",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2",
        db_path=fleet.DEFAULT_DB,
        lua_root=fleet.DEFAULT_LUA,
        tag="gseed_test",
        difficulties="prince",
        maps="Pangaea.lua,Continents.lua,Archipelago.lua",
        seed_start=940001,
        turns=360,
        temp=0.0,
        feat_schema=2,
        workers_per_vm=64,
        physical_cores=True,
        mirror_seats=False,
        fast=False,
        no_record_fct1=False,
        sealed=False,
        dev_ladder=False,
    )
    out_s = tmp_path / "out_gseed"
    out_s.mkdir()
    fleet._run_shard(
        {"name": "civ5-rl-exp4", "ip": "10.0.0.2", "remote_root": "/tmp/fc_fleet_g", "machine_type": "n2d-highcpu-128"},
        shard_idx=4,
        seed_start=940005,
        n_seeds=1,
        args=ns,
        checkpoint_name="cand.cvfc",
        champion_name=None,
        out_dir=out_s,
    )
    assert "--global-seed-start 940001" in seen_cmds[0]


@pytest.mark.parametrize("crash", [False, True])
def test_p0_3_named_vms_capped_to_max_useful_ssh_mux_and_eval_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash: bool
) -> None:
    """Named `--vms` caps to `max_useful` shards, enables SSH ControlMaster + 6 stop workers, and writes `eval_receipt.json`."""
    assert fleet.GCLOUD_STOP_MAX_WORKERS == 6
    ssh_cmd = fleet._ssh_base("10.0.0.7")
    assert "ControlMaster=auto" in ssh_cmd
    assert "ControlPersist=600" in ssh_cmd
    assert "ControlPath=/tmp/civ5_eval_ssh_%C" in ssh_cmd

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"CVFC_RECEIPT_TEST")
    expected_ckpt_sha = fc_eval.sha256_file(ckpt)
    booted: List[str] = []
    stopped: List[str] = []

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        booted.append(name)
        return {
            "name": name,
            "zone": zone,
            "ip": "10.0.0.77",
            "remote_root": "/tmp/rr",
            "machine_type": fleet.VM_MACHINE_TYPES.get(name, "n2d-highcpu-128"),
            "usable": True,
        }

    def fake_shard(
        vm: Dict[str, Any], *, shard_idx: int, seed_start: int, n_seeds: int, out_dir: Path, **kwargs: Any
    ) -> Path:
        maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
        rows = []
        for i in range(n_seeds):
            s = seed_start + i
            r = _make_game_row(
                arm="challenger",
                difficulty="prince",
                seed=s,
                map_name=fc_eval.assign_map_for_seed(s, maps, 940001),
                official_win=True,
            )
            if crash and s == 940002:
                r.update(rc=132, summary_valid=False, missing_audit=True, cp_leak=-1, official_win=False)
            r["engine_hash"] = "deadbeef1234"
            rows.append(r)
        p = out_dir / f"shard_{shard_idx}_games.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", lambda n, z: (stopped.append(n) or True))

    # Pass 20 named VMs for a 9-seed eval -> MUST cap to 9 VMs (0 idle VMs booted!)
    twenty_vms = ",".join(n for n, _z in fleet.DEFAULT_FLEET[:20])
    out_dir = tmp_path / "out_capped_named"
    rc = fleet.main(
        [
            "--mode", "sealed",
            "--checkpoint", str(ckpt),
            "--difficulties", "prince",
            "--seed-start", "940001",
            "--n-seeds", "9",
            "--vms", twenty_vms,
            "--no-claims",
            "--strict-zero-leak",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == (2 if crash else 0)
    assert len(booted) == 9
    assert len(stopped) == 9

    receipt_p = out_dir / "eval_receipt.json"
    assert receipt_p.is_file()
    receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    assert receipt["ok"] is (not crash)
    assert receipt["failed_games"] == int(crash)
    assert receipt["checkpoint_sha256"] == expected_ckpt_sha
    assert receipt["engine_sha256"] == "deadbeef1234"
    assert receipt["total_games"] == 9
    assert receipt["seed_start"] == 940001
    assert receipt["n_seeds"] == 9
    assert receipt["cp_leak"] == 0
    assert receipt["map_counts"] == {"Archipelago.lua": 3, "Continents.lua": 3, "Pangaea.lua": 3}


def test_partition_seeds_weighted_balances_heterogeneous_vcpus_with_map_alignment() -> None:
    # 360 seeds across [128, 96, 60] vCPU VMs -> contiguous, 3-aligned, strictly ordered by vCPU capacity
    chunks = fleet.partition_seeds_weighted(100001, 360, [128, 96, 60], align=3)
    assert len(chunks) == 3
    assert sum(cnt for _s, cnt in chunks) == 360
    assert all(cnt % 3 == 0 for _s, cnt in chunks)
    # Contiguous coverage
    assert chunks[0][0] == 100001
    for i in range(1, len(chunks)):
        assert chunks[i][0] == chunks[i - 1][0] + chunks[i - 1][1]
    # 128-vCPU VM gets substantially more seeds than 60-vCPU VM (~2.1x)
    assert chunks[0][1] > chunks[1][1] > chunks[2][1]
    assert chunks[0][1] >= 150 and chunks[2][1] <= 84

    # Equal weights fall back identically to partition_seeds
    assert fleet.partition_seeds_weighted(100001, 360, [96, 96, 96], align=3) == fleet.partition_seeds(100001, 360, 3, align=3)


def test_bug309_eval_speedups_isolates_warm_vms_and_registry_db(tmp_path: Path) -> None:
    """Bug #309: autouse fixture must isolate warm_vms.json and scientific_registry.db from live runs/."""
    assert fleet.DEFAULT_WARM_VMS_PATH.parent == tmp_path
    assert fleet.DEFAULT_REGISTRY_DB_PATH.parent == tmp_path
    assert fleet.DEFAULT_SPOT_HEALTH_PATH.parent == tmp_path
    assert fleet.DEFAULT_EXPERIMENT_LEDGER_PATH.parent == tmp_path
    assert fleet.load_warm_vms() == {}


@pytest.mark.parametrize("damage", ["empty", "drop", "duplicate", "map", "seat", "difficulty", "arm", "bad_seed", "bad_json"])
def test_download_rejects_incomplete_game_matrix(tmp_path, monkeypatch, damage):
    """A successful SCP and even an unchanged row count cannot establish complete pairs."""
    args = argparse.Namespace(
        mode="sealed", binary="bin", db_path="db", lua_root="lua", tag="matrix",
        difficulties="king", maps="Pangaea,Continents", seed_start=1310001,
        turns=330, temp=0., feat_schema=2, workers_per_vm=4, mirror_seats=True,
        fast=True, sealed=False,
    )
    vm = dict(name="worker", ip="localhost", remote_root="/tmp/fixture")
    monkeypatch.setattr(fleet.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0))
    rows = [
        dict(seed=seed, map=mp, arm=arm, seat=seat, difficulty=diff)
        for seed, mp in [(1310002, "Continents"), (1310003, "Pangaea")]
        for arm in ("champion", "challenger")
        for diff in ("deity", "immortal")
        for seat in (0, 1)
    ]
    lines = list(map(json.dumps, reversed(rows)))
    monkeypatch.setattr(fleet, "_scp_from", lambda ip, src, dst, **kw: dst.write_text("\n".join(lines)))

    def download():
        return fleet._run_shard(
            vm, shard_idx=2, seed_start=1310002, n_seeds=2, args=args,
            checkpoint_name="cand.cvfc", champion_name="base.cvfc", out_dir=tmp_path,
            difficulties_override="immortal,deity", stage_label="wave2",
        )

    assert download().is_file()
    if damage == "empty":
        lines.clear()
    elif damage == "drop":
        lines.pop()
    elif damage == "duplicate":
        lines[-1] = lines[0]
    elif damage == "bad_json":
        lines[-1] = "{"
    elif damage == "bad_seed":
        lines[-1] = json.dumps(dict(rows[0], seed=1310002.5))
    else:
        replacements = {"map": "Pangaea", "seat": 1, "difficulty": "immortal", "arm": "challenger"}
        lines[-1] = json.dumps({**rows[0], damage: replacements[damage]})
    with pytest.raises(fleet.ShardExecutionError) as err:
        download()
    assert not err.value.is_spot_preemption


@pytest.mark.parametrize("skip_h2h", [True, False])
def test_fishtest_download_requires_h2h_only_on_first_stage(tmp_path, skip_h2h):
    path = tmp_path / "stage.jsonl"
    rows = [
        dict(seed=31, map="Pangaea", arm=arm, seat=0, difficulty="king")
        for arm in ("champion", "challenger")
    ]
    h2h = [dict(row, arm="h2h_" + row["arm"], difficulty="h2h") for row in rows]

    def validate(games):
        path.write_text("\n".join(map(json.dumps, games)))
        fleet._validate_shard_jsonl_seeds(
            path, seed_start=31, n_seeds=1, shard_idx=0, vm_name="worker",
            global_seed_start=31, maps=["Pangaea"], difficulties=["king"],
            paired=True, mirror_seats=True, fishtest=True, skip_h2h=skip_h2h,
        )

    validate(rows if skip_h2h else rows + h2h)
    with pytest.raises(fleet.ShardExecutionError):
        validate(rows + h2h[:1])
