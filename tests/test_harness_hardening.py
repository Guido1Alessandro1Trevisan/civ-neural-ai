#!/usr/bin/env python3
"""Tests for harness, ledger, and fleet hardening fixes (Auditor A gaps)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_controller_harness as harness  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_lab_coord as coord  # noqa: E402
import fc_lab_ledger as ledger  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Crashed-gate deadlock reaper (scripts/fc_lab_coord.py)
# ---------------------------------------------------------------------------


def test_running_gate_stores_pid_and_expires_ts_default_ttl(tmp_path: Path) -> None:
    q = tmp_path / "candidates.jsonl"
    now = 1_765_100_000.0
    coord.enqueue_candidate(
        q,
        candidate_id="cand_v1",
        checkpoint_path="/tmp/cand_v1.cvfc",
        engine_sha256="610ea0d8fdfc",
        baseline_id="cf_trade_plus_sci_safe_c6",
        hypothesis_id="H42",
        mechanism_tag="adapter_rank16",
        now_ts=now,
    )
    t_run = coord.transition_candidate(
        q,
        "cand_v1",
        "running_virgin",
        owner="track6",
        pid=os.getpid(),
        now_ts=now + 10.0,
    )
    assert t_run["pid"] == os.getpid()
    assert t_run["expires_ts"] == pytest.approx(now + 10.0 + 3600.0)
    assert t_run["hypothesis_id"] == "H42"
    assert t_run["mechanism_tag"] == "adapter_rank16"

    # Live PID and unexpired TTL -> stays in running, NOT requeued
    summary = coord.summarize_candidate_queue(q, now_ts=now + 100.0)
    assert len(summary["running"]) == 1
    assert len(summary["queued"]) == 0
    assert summary["requeued"] == []


def test_dead_pid_reaps_running_virgin_and_rep2_immediately(tmp_path: Path) -> None:
    q = tmp_path / "candidates.jsonl"
    now = 1_765_100_000.0
    for cid, st in (("cand_virgin", "running_virgin"), ("cand_rep2", "running_rep2")):
        coord.enqueue_candidate(
            q,
            candidate_id=cid,
            checkpoint_path=f"/tmp/{cid}.cvfc",
            engine_sha256="610ea0d8fdfc",
            baseline_id="armD",
            now_ts=now,
        )
        coord.transition_candidate(
            q,
            cid,
            st,
            owner="track6",
            pid=999_999,  # Dead PID
            ttl_sec=3600.0,
            now_ts=now + 5.0,
        )

    # Even 10s later (well before 3600s TTL), dead PIDs are immediately reaped!
    summary = coord.summarize_candidate_queue(q, now_ts=now + 15.0, auto_requeue_stale=True)
    assert summary["running"] == []
    assert sorted(summary["requeued"]) == ["cand_rep2", "cand_virgin"]
    by_id = {r["candidate_id"]: r for r in summary["queued"]}
    assert by_id["cand_virgin"]["state"] == "queued_virgin"
    assert by_id["cand_rep2"]["state"] == "queued_rep2"
    assert by_id["cand_virgin"]["engine_sha256"] == "610ea0d8fdfc"

    # Second call is idempotent (no duplicate requeue lines appended)
    lines_before = len(q.read_text(encoding="utf-8").splitlines())
    summary2 = coord.summarize_candidate_queue(q, now_ts=now + 20.0, auto_requeue_stale=True)
    lines_after = len(q.read_text(encoding="utf-8").splitlines())
    assert lines_after == lines_before
    assert summary2["requeued"] == []
    assert len(summary2["queued"]) == 2


def test_expired_ttl_reaps_gate_and_unblocks_watchdog(tmp_path: Path) -> None:
    q = tmp_path / "candidates.jsonl"
    now = 1_765_100_000.0
    coord.enqueue_candidate(
        q,
        candidate_id="cand_ttl",
        checkpoint_path="/tmp/cand_ttl.cvfc",
        engine_sha256="610ea0d8fdfc",
        baseline_id="armD",
        now_ts=now,
    )
    coord.transition_candidate(
        q,
        "cand_ttl",
        "running_virgin",
        owner="track6",
        pid=os.getpid(),  # Still alive, e.g. hung process
        ttl_sec=1800.0,
        now_ts=now,
    )

    # Dry inspection (auto_requeue_stale=False) does not mutate queue file
    lines_before = len(q.read_text(encoding="utf-8").splitlines())
    dry = coord.summarize_candidate_queue(q, now_ts=now + 1801.0, auto_requeue_stale=False)
    assert len(q.read_text(encoding="utf-8").splitlines()) == lines_before
    assert dry["running"] == []
    assert len(dry["queued"]) == 1
    assert dry["queued"][0]["state"] == "queued_virgin"
    assert dry["requeued"] == ["cand_ttl"]

    # Mutating reap appends durable queued_virgin transition & unblocks watchdog
    reaped = coord.summarize_candidate_queue(q, now_ts=now + 1801.0, auto_requeue_stale=True)
    assert len(q.read_text(encoding="utf-8").splitlines()) == lines_before + 1
    assert reaped["running"] == []
    assert len(reaped["queued"]) == 1

    # Verify watchdog fires PROMOTION_QUEUE_IDLE instead of staying deadlocked
    cfg = harness.HarnessConfig(
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=q,
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    snap = harness.LabSnapshot(
        now_ts=now + 1805.0,
        total_virgin_gates=2,
        failed_virgin_gates=1,
        recent_zero_promo_streak=1,
        minutes_since_last_promotion=30.0,
        screens_per_hr=6.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=10.0,
        running_cpu_vms=["v1"],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=reaped["queued"],
        running_gates=reaped["running"],
        active_subagents=4,
        active_tasks=1,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
    )
    trigs = harness.evaluate_triggers(
        snap,
        {"last_fired": {"COUNCIL_BACKSTOP": now + 1800.0}, "last_audited_failed_gates": 1},
        cfg,
    )
    assert [t["kind"] for t in trigs] == ["PROMOTION_QUEUE_IDLE"]


def test_legacy_running_gate_without_expires_ts_reaped_by_default_ttl(tmp_path: Path) -> None:
    q = tmp_path / "candidates.jsonl"
    now = 1_765_100_000.0
    legacy_row = {
        "candidate_id": "legacy_stuck",
        "checkpoint_path": "/tmp/old.cvfc",
        "checkpoint_sha256": "deadbeef12345678",
        "engine_sha256": "610ea0d8fdfc",
        "baseline_id": "armD",
        "seed_panel": "899501..899518",
        "state": "running_virgin",
        "owner": "track6",
        "screen_metrics": {},
        "note": "pre-reaper row",
        "updated_ts": now - 4000.0,
    }
    q.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")
    summary = coord.summarize_candidate_queue(q, now_ts=now, auto_requeue_stale=True)
    assert summary["running"] == []
    assert summary["requeued"] == ["legacy_stuck"]
    assert summary["queued"][0]["state"] == "queued_virgin"


# ---------------------------------------------------------------------------
# 2. Unified record_type schema in scripts/fc_lab_ledger.py
# ---------------------------------------------------------------------------


def test_wave_record_type_default_serialization_and_roundtrip() -> None:
    rec = ledger.create_wave_record(
        wave_id="w_rt_1",
        candidate="cand_a",
        parent_champion="armD",
        wall_minutes=12.0,
        compute_usd=0.25,
        confirmed_improvement=False,
    )
    assert rec.record_type == "virgin_gate"
    d = rec.to_dict()
    assert d["record_type"] == "virgin_gate"

    rep = ledger.create_wave_record(
        wave_id="w_rt_2",
        candidate="cand_b",
        parent_champion="armD",
        wall_minutes=14.0,
        compute_usd=0.30,
        confirmed_improvement=False,
        record_type="replication_gate",
    )
    assert rep.to_dict()["record_type"] == "replication_gate"
    rep_back = ledger.WaveRecord.from_dict(rep.to_dict(), strict=True)
    assert rep_back.record_type == "replication_gate"

    # Backward-compatible default when legacy dict omits record_type
    legacy = dict(d)
    legacy.pop("record_type")
    legacy_back = ledger.WaveRecord.from_dict(legacy, strict=True)
    assert legacy_back.record_type == "virgin_gate"


def test_load_ledger_skips_and_partitions_non_wave_rows_without_crashing(tmp_path: Path) -> None:
    lp = tmp_path / "mixed_ledger.jsonl"
    wave1 = ledger.create_wave_record(
        wave_id="virgin_gate_w1",
        candidate="cand_w1",
        parent_champion="armD",
        wall_minutes=15.0,
        compute_usd=0.40,
        confirmed_improvement=True,
        paired_virgin_gate_passed=True,
        holm_bonferroni_passed=True,
        adjusted_p_value=0.01,
        record_type="virgin_gate",
    )
    wave2 = ledger.create_wave_record(
        wave_id="rep2_w1",
        candidate="cand_w1",
        parent_champion="armD",
        wall_minutes=14.0,
        compute_usd=0.35,
        confirmed_improvement=False,
        record_type="replication_gate",
    )
    mixed_lines = [
        json.dumps(wave1.to_dict()),
        # Non-wave lightweight rows lacking parent_champion / wall_minutes / confirmed_improvement
        json.dumps({"wave_id": "fs01_soup6", "record_type": "fast_screen", "candidate": "soup6", "compute_usd": 0.07}),
        json.dumps({"wave_id": "s03_triage", "record_type": "gpu_triage", "candidate": "sweep12", "compute_usd": 0.14}),
        json.dumps({"wave_id": "diag_v22", "record_type": "diagnostic", "candidate": "v22_probe", "compute_usd": 0.05}),
        # Untyped partial diagnostic row (missing parent_champion / wall_minutes)
        json.dumps({"wave_id": "gate0_v21_vs_v22", "candidate": "v22_armD", "compute_usd": 0.28}),
        json.dumps(wave2.to_dict()),
    ]
    lp.write_text("\n".join(mixed_lines) + "\n", encoding="utf-8")

    # load_ledger(strict=False) cleanly loads ONLY the 2 WaveRecords and never crashes!
    waves = ledger.load_ledger(lp, strict=False)
    assert [w.wave_id for w in waves] == ["virgin_gate_w1", "rep2_w1"]
    assert [w.record_type for w in waves] == ["virgin_gate", "replication_gate"]

    # load_ledger_partitioned separates wave vs non-wave rows
    waves_p, non_wave = ledger.load_ledger_partitioned(lp, strict=False)
    assert len(waves_p) == 2
    assert len(non_wave) == 4
    assert [r["wave_id"] for r in non_wave] == ["fs01_soup6", "s03_triage", "diag_v22", "gate0_v21_vs_v22"]

    # Summary & markdown dashboard succeed on mixed ledger
    summary = ledger.compute_ledger_summary(waves)
    assert summary["cumulative"]["n_waves"] == 2
    assert summary["cumulative"]["confirmed_improvements"] == 1
    md = ledger.render_markdown_dashboard(waves)
    assert "virgin_gate_w1" in md
    assert ledger.main(["summary", "--ledger", str(lp), "--json"]) == 0

    # In strict=True, explicitly typed non-wave rows are STILL skipped cleanly
    lp_typed = tmp_path / "typed_mixed.jsonl"
    lp_typed.write_text(
        "\n".join(
            [
                json.dumps(wave1.to_dict()),
                json.dumps({"wave_id": "fs02", "record_type": "fast_screen", "candidate": "c2"}),
                json.dumps({"wave_id": "gt02", "record_type": "gpu_triage", "candidate": "c3"}),
                json.dumps({"wave_id": "dg02", "record_type": "diagnostic", "candidate": "c4"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    strict_waves = ledger.load_ledger(lp_typed, strict=True)
    assert len(strict_waves) == 1
    assert strict_waves[0].wave_id == "virgin_gate_w1"


# ---------------------------------------------------------------------------
# 3. 14-VM Spot CPU fleet + v22 default + atomic lease guard (fc_eval_fleet.py)
# ---------------------------------------------------------------------------


def test_fleet_exposes_all_14_spot_vms_and_v22_default() -> None:
    expected_vms = {
        "civ5-rl-train-1",
        "civ5-rl-exp2",
        "civ5-rl-exp3",
        "civ5-rl-exp4",
        "civ5-rl-big-c1",
        "civ5-rl-big-e1",
        "civ5-rl-big-e4",
        "civ5-rl-big-w2",
        "civ5-rl-big-w4",
        "civ5-rl-big-w4n",
        "civ5-rl-big-e5",
        "civ5-rl-big-e5n",
        "civ5-rl-big-s1",
        "civ5-rl-big-s1n",
    }
    assert len(fleet.DEFAULT_FLEET) == 14
    names = [name for name, _zone in fleet.DEFAULT_FLEET]
    zones = [zone for _name, zone in fleet.DEFAULT_FLEET]
    assert set(names) == expected_vms
    assert len(set(names)) == 14
    assert len(set(zones)) == 14
    assert fleet.DEFAULT_BIN.endswith("civ5-headless-fc-pure-v22-avx2")
    assert "v21" not in fleet.DEFAULT_BIN


def test_fleet_atomic_lease_guard_only_starts_stops_and_releases_claimed_vms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()

    # Pre-claim first two VMs for another track
    assert coord.claim_resource(claims_dir, "civ5-rl-train-1", owner="trackB", ttl_sec=3600, pid=os.getpid())
    assert coord.claim_resource(claims_dir, "civ5-rl-exp2", owner="trackC", ttl_sec=3600, pid=os.getpid())

    started: List[str] = []
    stopped: List[str] = []

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        started.append(name)
        return {"name": name, "zone": zone, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "usable": True}

    def fake_shard(vm: Dict[str, Any], *, shard_idx: int, out_dir: Path, **kwargs: Any) -> Path:
        raise RuntimeError("simulated mid-eval failure")

    def fake_stop(name: str, zone: str) -> None:
        stopped.append(name)

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", fake_stop)

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"dummy")
    out_dir = tmp_path / "eval_out"

    # Run with --claims-dir (existing dir auto-enables claims!) and --claim-owner track6
    with pytest.raises(RuntimeError, match="simulated mid-eval failure"):
        fleet.main(
            [
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(out_dir),
                "--vms",
                "2",
                "--fleet-offset",
                "0",
                "--claims-dir",
                str(claims_dir),
                "--claim-owner",
                "track6",
            ]
        )

    # MUST skip trackB/trackC's VMs and claim/start/stop ONLY the next 2 unclaimed VMs!
    assert sorted(started) == ["civ5-rl-big-w2", "civ5-rl-exp4"]
    assert sorted(stopped) == ["civ5-rl-big-w2", "civ5-rl-exp4"]
    assert "civ5-rl-train-1" not in started and "civ5-rl-train-1" not in stopped
    assert "civ5-rl-exp2" not in started and "civ5-rl-exp2" not in stopped

    # track6's claims MUST be released in finally, while trackB/trackC's claims stay intact!
    active = coord.list_active_claims(claims_dir)
    assert set(active.keys()) == {"civ5-rl-train-1", "civ5-rl-exp2"}
    assert active["civ5-rl-train-1"]["owner"] == "trackB"
    assert active["civ5-rl-exp2"]["owner"] == "trackC"


def test_fleet_claims_exhausted_starts_and_stops_zero_vms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims_dir = tmp_path / "claims_full"
    for name, _zone in fleet.DEFAULT_FLEET:
        assert coord.claim_resource(claims_dir, name, owner="other_track", ttl_sec=3600, pid=os.getpid())

    started: List[str] = []
    stopped: List[str] = []
    monkeypatch.setattr(fleet, "_start_and_prepare_vm", lambda name, zone, **kw: started.append(name))
    monkeypatch.setattr(fleet, "_stop_vm", lambda name, zone: stopped.append(name))

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"dummy")
    with pytest.raises(RuntimeError, match="No unclaimed Spot CPU VMs"):
        fleet.main(
            [
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(tmp_path / "out"),
                "--vms",
                "3",
                "--use-claims",
                "--claims-dir",
                str(claims_dir),
                "--claim-owner",
                "track6",
            ]
        )
    assert started == []
    assert stopped == []
    assert len(coord.list_active_claims(claims_dir)) == 14


# ---------------------------------------------------------------------------
# 4. AGENTS.md post-compaction memory pointer
# ---------------------------------------------------------------------------


def test_agents_md_points_to_institutional_memory() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "docs/controller_harness.md" in agents_md
    assert "runs/candidates.jsonl" in agents_md
    assert "experiments/hypotheses.jsonl" in agents_md
