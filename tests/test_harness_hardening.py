#!/usr/bin/env python3
"""Tests for harness, ledger, and fleet hardening fixes (Auditor A gaps)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_backwards_curriculum as bc  # noqa: E402
import fc_controller_harness as harness  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_lab_coord as coord  # noqa: E402
import fc_lab_ledger as ledger  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_spot_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fleet, "DEFAULT_SPOT_HEALTH_PATH", tmp_path / "spot_health.json")
    monkeypatch.setattr(fleet, "DEFAULT_WARM_VMS_PATH", tmp_path / "warm_vms.json")
    monkeypatch.setattr(fleet, "DEFAULT_EXPERIMENT_LEDGER_PATH", tmp_path / "EXPERIMENT_LEDGER.jsonl")
    monkeypatch.setattr(fleet, "DEFAULT_REGISTRY_DB_PATH", tmp_path / "scientific_registry.db")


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

    # Verify pure infra guard reaps stale gate on run_once without interrupting live controller
    cfg = harness.HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=q,
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    coord.transition_candidate(q, "cand_ttl", "running_virgin", owner="track6", pid=os.getpid(), ttl_sec=1800.0, now_ts=now)
    res = harness.run_once(
        cfg,
        now_ts=now + 1805.0,
        list_vms_fn=lambda _c: [],
        alive_fn=lambda _s: True,
        free_gb_override=100.0,
    )
    assert res["requeued_gates"] == ["cand_ttl"]
    assert res["restarted"] is False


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
        "civ5-rl-big-c3",
        "civ5-rl-big-e2",
        "civ5-rl-big-e4c",
        "civ5-rl-big-w4c",
        "civ5-rl-n2-c1a",
        "civ5-rl-n2-e1d",
        "civ5-rl-n2-e4a",
        "civ5-rl-n2-w1b",
        "civ5-rl-n2-w2b",
        "civ5-rl-n2-w3a",
        "civ5-rl-na1-n2d",
        "civ5-rl-na1-n2a",
        "civ5-rl-na1-n2b",
        "civ5-rl-na1-c2",
        "civ5-rl-na2-n2",
        "civ5-rl-n2-e5c",
        "civ5-rl-n2-s1c",
        "civ5-rl-n2-w4c",
        "civ5-rl-n2d-w1b",
        "civ5-rl-n2d-w3a",
        "civ5-rl-t2d-w1b",
        "civ5-rl-n2d-e5a",
        "civ5-rl-n2d-s1a",
        "civ5-rl-c2-c1a",
        "civ5-rl-c2-e1b",
        "civ5-rl-c2-e4a",
        "civ5-rl-c2-e5a",
        "civ5-rl-c2-w2a",
        "civ5-rl-c2d-c1a",
        "civ5-rl-c2d-e4a",
    }
    assert len(fleet.DEFAULT_FLEET) == 44
    names = [name for name, _zone in fleet.DEFAULT_FLEET]
    zones = [zone for _name, zone in fleet.DEFAULT_FLEET]
    assert set(names) == expected_vms
    assert len(set(names)) == 44
    assert len(set(zones)) >= 22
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

    # MUST skip trackB/trackC's VMs and claim/start/stop ONLY the next 2 unclaimed healthy VMs!
    # (civ5-rl-big-w2 is demoted by default, so big-w4 is selected ahead of big-w2)
    assert sorted(started) == ["civ5-rl-big-w4", "civ5-rl-exp4"]
    assert sorted(stopped) == ["civ5-rl-big-w4", "civ5-rl-exp4"]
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
    assert len(coord.list_active_claims(claims_dir)) == len(fleet.DEFAULT_FLEET)


# ---------------------------------------------------------------------------
# 4. AGENTS.md post-compaction memory pointer
# ---------------------------------------------------------------------------


def test_agents_md_points_to_institutional_memory() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "docs/research_program.md" in agents_md
    assert "runs/experiments.jsonl" in agents_md
    assert "runs/BOARD.md" in agents_md
    assert "runs/HANDOFF.md" in agents_md
    assert "docs/controller_harness.md" in agents_md
    assert "runs/candidates.jsonl" in agents_md
    assert "experiments/hypotheses.jsonl" in agents_md


# ---------------------------------------------------------------------------
# 5. Signal teardown (SIGTERM / SIGHUP), timeouts, & stop-failure claim guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_fleet_signal_triggers_teardown_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sig: signal.Signals
) -> None:
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()
    stopped: List[str] = []
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_hup = signal.getsignal(signal.SIGHUP)

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        return {"name": name, "zone": zone, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "usable": True}

    def fake_shard(vm: Dict[str, Any], *, shard_idx: int, out_dir: Path, **kwargs: Any) -> Path:
        os.kill(os.getpid(), sig)
        raise AssertionError("unreachable after signal")

    def fake_stop(name: str, zone: str) -> bool:
        stopped.append(name)
        return True

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", fake_stop)

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"dummy")

    with pytest.raises(SystemExit) as exc_info:
        fleet.main(
            [
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(tmp_path / "out"),
                "--vms",
                "1",
                "--claims-dir",
                str(claims_dir),
                "--claim-owner",
                "sig_owner",
            ]
        )

    assert exc_info.value.code == 128 + int(sig)
    assert stopped == [fleet.DEFAULT_FLEET[0][0]]
    assert coord.list_active_claims(claims_dir) == {}
    assert signal.getsignal(signal.SIGTERM) is prev_term
    assert signal.getsignal(signal.SIGHUP) is prev_hup


def test_stop_vm_retries_once_and_passes_explicit_timeout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_run_retry(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append({"cmd": cmd, "kwargs": kwargs})
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="transient 503")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_run_retry)
    ok = fleet._stop_vm("civ5-rl-train-1", "us-central1-a", retry_delay_sec=0.0)
    assert ok is True
    assert len(calls) == 2
    assert all(c["kwargs"].get("timeout") == fleet.GCLOUD_STOP_TIMEOUT_SEC for c in calls)

    # Both attempts fail -> returns False and logs explicit warning (never $0.00/hr success)
    calls.clear()

    def fake_run_fail(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="permission denied")

    monkeypatch.setattr(fleet.subprocess, "run", fake_run_fail)
    ok_fail = fleet._stop_vm("civ5-rl-train-1", "us-central1-a", retry_delay_sec=0.0)
    out = capsys.readouterr().out
    assert ok_fail is False
    assert len(calls) == 2
    assert "FAILED to stop" in out
    assert "STOPPED ($0.00/hr)" not in out


def test_fleet_failed_stop_does_not_claim_zero_cost_or_release_failed_vm_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        return {"name": name, "zone": zone, "ip": "10.0.0.1", "remote_root": "/tmp/rr", "usable": True}

    def fake_shard(vm: Dict[str, Any], *, shard_idx: int, out_dir: Path, **kwargs: Any) -> Path:
        raise RuntimeError("boom during eval")

    fail_vm = fleet.DEFAULT_FLEET[0][0]
    ok_vm = fleet.DEFAULT_FLEET[1][0]

    def fake_stop(name: str, zone: str) -> bool:
        return name != fail_vm

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_run_shard", fake_shard)
    monkeypatch.setattr(fleet, "_stop_vm", fake_stop)

    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"dummy")

    with pytest.raises(RuntimeError, match="boom during eval"):
        fleet.main(
            [
                "--checkpoint",
                str(ckpt),
                "--out-dir",
                str(tmp_path / "out"),
                "--vms",
                "2",
                "--claims-dir",
                str(claims_dir),
                "--claim-owner",
                "track_failstop",
            ]
        )

    out = capsys.readouterr().out
    assert "STOPPED ($0.00/hr)" not in out
    assert "FAILED to stop" in out
    # ok_vm's claim MUST be released; fail_vm's claim MUST remain active!
    active = coord.list_active_claims(claims_dir)
    assert set(active.keys()) == {fail_vm}
    assert active[fail_vm]["owner"] == "track_failstop"
    assert ok_vm not in active


def test_fleet_ssh_scp_options_timeouts_and_claim_renewal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssh_cmd = fleet._ssh_base("10.0.0.5")
    assert "BatchMode=yes" in ssh_cmd
    assert "ServerAliveInterval=30" in ssh_cmd
    assert "ServerAliveCountMax=3" in ssh_cmd

    recorded: List[Dict[str, Any]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        recorded.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fleet.subprocess, "run", fake_run)
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    fleet._scp_to([p], "10.0.0.5", "/tmp/")
    fleet._scp_from("10.0.0.5", "/tmp/f.txt", tmp_path / "f2.txt")
    assert len(recorded) == 2
    for rec in recorded:
        assert "BatchMode=yes" in rec["cmd"]
        assert "ServerAliveInterval=30" in rec["cmd"]
        assert "ServerAliveCountMax=3" in rec["cmd"]
        assert rec["kwargs"].get("timeout") == fleet.SCP_TIMEOUT_SEC

    # Claim renewal works with real fc_lab_coord.renew_claim
    claims_dir = tmp_path / "claims_renew"
    now = 1_765_200_000.0
    vm_pair = [("civ5-rl-train-1", "us-central1-a")]
    assert coord.claim_resource(claims_dir, "civ5-rl-train-1", owner="ownerA", ttl_sec=600.0, pid=os.getpid(), now_ts=now)
    renewed = fleet.renew_vm_claims(
        vm_pair, claims_dir=claims_dir, owner="ownerA", ttl_sec=3600.0, now_ts=now + 500.0
    )
    assert renewed == ["civ5-rl-train-1"]
    active = coord.list_active_claims(claims_dir, now_ts=now + 1000.0)
    assert active["civ5-rl-train-1"]["expires_ts"] == pytest.approx(now + 500.0 + 3600.0)

    # Also verify graceful fallback when fc_lab_coord.renew_claim is absent
    monkeypatch.delattr(coord, "renew_claim", raising=False)
    renewed_fallback = fleet.renew_vm_claims(
        vm_pair, claims_dir=claims_dir, owner="ownerA", ttl_sec=2400.0, now_ts=now + 700.0
    )
    assert renewed_fallback == ["civ5-rl-train-1"]
    active2 = coord.list_active_claims(claims_dir, now_ts=now + 1000.0)
    assert active2["civ5-rl-train-1"]["expires_ts"] == pytest.approx(now + 700.0 + 2400.0)


# ---------------------------------------------------------------------------
# 6. WaveRecord(primary_endpoint_preregistered=True) validation & roundtrip
# ---------------------------------------------------------------------------


def test_wave_record_primary_endpoint_preregistered_validation_roundtrip_and_cli(tmp_path: Path) -> None:
    # 1. Valid pre-registered single primary endpoint confirmation WITHOUT Holm-Bonferroni
    rec = ledger.create_wave_record(
        wave_id="w_prereg_1",
        candidate="cand_prereg",
        parent_champion="armD",
        wall_minutes=18.0,
        compute_usd=0.45,
        confirmed_improvement=True,
        paired_virgin_gate_passed=True,
        holm_bonferroni_passed=False,
        primary_endpoint_preregistered=True,
        raw_p_value=0.018,
        alpha=0.05,
        unassisted_official_wins={
            "King": {
                "n_games": 18,
                "official_non_time_wins": 14,
                "official_time_wins": 1,
                "unfinished_t360": 0,
                "cp_leak": 0,
            }
        },
    )
    assert rec.primary_endpoint_preregistered is True
    assert rec.holm_bonferroni_passed is False

    # Roundtrip to_dict -> from_dict(strict=True)
    d = rec.to_dict()
    assert d["primary_endpoint_preregistered"] is True
    rec_back = ledger.WaveRecord.from_dict(d, strict=True)
    assert rec_back == rec

    # Summary & markdown dashboard MUST count it as confirmed (not BLOCKED!)
    summary = ledger.compute_ledger_summary([rec_back])
    assert summary["cumulative"]["confirmed_improvements"] == 1
    assert summary["integrity_warnings"] == []
    md = ledger.render_markdown_dashboard([rec_back])
    assert "| YES | V/PR |" in md

    # Legacy dict without primary_endpoint_preregistered defaults cleanly to False
    legacy = dict(d)
    legacy.pop("primary_endpoint_preregistered")
    legacy["confirmed_improvement"] = False
    legacy_back = ledger.WaveRecord.from_dict(legacy, strict=True)
    assert legacy_back.primary_endpoint_preregistered is False

    # 2. Invalid pre-registered cases MUST be blocked by WaveRecord.validate()
    # Missing raw_p_value
    with pytest.raises(ledger.LedgerValidationError, match="raw_p_value"):
        ledger.create_wave_record(
            wave_id="w_prereg_nop",
            candidate="c",
            parent_champion="p",
            wall_minutes=10.0,
            compute_usd=0.1,
            confirmed_improvement=True,
            paired_virgin_gate_passed=True,
            primary_endpoint_preregistered=True,
            raw_p_value=None,
        )

    # raw_p_value > alpha
    with pytest.raises(ledger.LedgerValidationError, match="exceeds alpha"):
        ledger.create_wave_record(
            wave_id="w_prereg_highp",
            candidate="c",
            parent_champion="p",
            wall_minutes=10.0,
            compute_usd=0.1,
            confirmed_improvement=True,
            paired_virgin_gate_passed=True,
            primary_endpoint_preregistered=True,
            raw_p_value=0.07,
            alpha=0.05,
        )

    # cp_leak > 0 still blocks confirmation even with primary_endpoint_preregistered=True
    with pytest.raises(ledger.LedgerValidationError, match="cp_leak == 0"):
        ledger.create_wave_record(
            wave_id="w_prereg_leak",
            candidate="c",
            parent_champion="p",
            wall_minutes=10.0,
            compute_usd=0.1,
            confirmed_improvement=True,
            paired_virgin_gate_passed=True,
            primary_endpoint_preregistered=True,
            raw_p_value=0.01,
            unassisted_official_wins={"King": {"n_games": 18, "official_non_time_wins": 10, "cp_leak": 1}},
        )

    # 3. CLI --primary-endpoint-preregistered end-to-end
    lp = tmp_path / "prereg_ledger.jsonl"
    rc = ledger.main(
        [
            "record",
            "--ledger",
            str(lp),
            "--wave-id",
            "w_cli_prereg",
            "--candidate",
            "cand_cli",
            "--parent-champion",
            "armD",
            "--wall-minutes",
            "15.0",
            "--compute-usd",
            "0.30",
            "--confirmed-improvement",
            "--paired-virgin-gate-passed",
            "--primary-endpoint-preregistered",
            "--raw-p-value",
            "0.012",
        ]
    )
    assert rc == 0
    loaded = ledger.load_ledger(lp, strict=True)
    assert len(loaded) == 1
    assert loaded[0].primary_endpoint_preregistered is True
    assert loaded[0].confirmed_improvement is True
    assert ledger.compute_ledger_summary(loaded)["cumulative"]["confirmed_improvements"] == 1


# ---------------------------------------------------------------------------
# 7. BackwardsCurriculumSpotRunner: signals, claims, timeouts, & /dev/shm cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_backwards_curriculum_spot_runner_signal_and_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sig: signal.Signals, capsys: pytest.CaptureFixture[str]
) -> None:
    claims_dir = tmp_path / "bcurr_claims"
    claims_dir.mkdir()
    # Pre-claim first VM by another track so SpotRunner MUST skip it!
    first_vm = fleet.DEFAULT_FLEET[0][0]
    second_vm = fleet.DEFAULT_FLEET[1][0]
    assert coord.claim_resource(claims_dir, first_vm, owner="other_track", ttl_sec=3600.0, pid=os.getpid())

    started: List[str] = []
    stopped: List[str] = []
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_hup = signal.getsignal(signal.SIGHUP)

    def fake_start(name: str, zone: str, **kwargs: Any) -> Dict[str, Any]:
        started.append(name)
        return {"name": name, "zone": zone, "ip": "10.0.0.9", "remote_root": "/tmp/rr", "usable": True}

    def fake_stop(name: str, zone: str) -> bool:
        stopped.append(name)
        return True

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", fake_start)
    monkeypatch.setattr(fleet, "_stop_vm", fake_stop)

    ckpt = tmp_path / "ckpt.cvfc"
    ckpt.write_bytes(b"CVFC")

    runner = bc.BackwardsCurriculumSpotRunner(
        checkpoint=str(ckpt),
        vms=1,
        use_claims=True,
        claims_dir=claims_dir,
        claim_owner="bcurr_sig_owner",
    )
    with pytest.raises(SystemExit) as exc_info:
        with runner:
            assert started == [second_vm]
            os.kill(os.getpid(), sig)

    assert exc_info.value.code == 128 + int(sig)
    assert stopped == [second_vm]
    assert first_vm not in started and first_vm not in stopped
    active = coord.list_active_claims(claims_dir)
    assert set(active.keys()) == {first_vm}
    assert signal.getsignal(signal.SIGTERM) is prev_term
    assert signal.getsignal(signal.SIGHUP) is prev_hup
    assert "STOPPED ($0.00/hr)" in capsys.readouterr().out


def test_backwards_curriculum_spot_runner_failed_stop_keeps_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    claims_dir = tmp_path / "bcurr_fail_claims"
    claims_dir.mkdir()
    vm0 = fleet.DEFAULT_FLEET[0][0]

    monkeypatch.setattr(
        fleet,
        "_start_and_prepare_vm",
        lambda name, zone, **kw: {"name": name, "zone": zone, "ip": "10.0.0.9", "remote_root": "/tmp/rr", "usable": True},
    )
    monkeypatch.setattr(fleet, "_stop_vm", lambda name, zone: False)

    ckpt = tmp_path / "ckpt.cvfc"
    ckpt.write_bytes(b"CVFC")

    with bc.BackwardsCurriculumSpotRunner(
        checkpoint=str(ckpt),
        vms=1,
        use_claims=True,
        claims_dir=claims_dir,
        claim_owner="bcurr_fail_owner",
    ):
        pass

    out = capsys.readouterr().out
    assert "STOPPED ($0.00/hr)" not in out
    assert "FAILED to stop" in out
    active = coord.list_active_claims(claims_dir)
    assert set(active.keys()) == {vm0}
    assert active[vm0]["owner"] == "bcurr_fail_owner"


def test_backwards_curriculum_remote_run_job_cleans_dev_shm_on_timeout(tmp_path: Path) -> None:
    # Create a fake binary that sleeps longer than job_timeout_sec and writes a temp marker
    fake_db = tmp_path / "equal.db"
    fake_db.write_bytes(b"SQLITE_DUMMY_BYTES")
    fake_lua = tmp_path / "lua"
    fake_lua.mkdir()
    fake_bin = tmp_path / "slow_civ5_bin.py"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "time.sleep(5.0)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    shm_root = tmp_path / "fake_dev_shm"
    shm_root.mkdir()
    save_dir = tmp_path / "saves"
    save_dir.mkdir()
    (save_dir / "s_timeout.Civ5Save").write_bytes(b"CIV5SAVE_DUMMY")
    fct1_dir = tmp_path / "fct1"
    fct1_dir.mkdir()

    runner = bc.BackwardsCurriculumSpotRunner(
        binary=str(fake_bin),
        db_path=str(fake_db),
        lua_root=str(fake_lua),
        workers_per_vm=1,
        job_timeout_sec=0.25,
    )
    job_payload = [
        {
            "job_idx": 0,
            "stage_code": "E",
            "save_id": "s_timeout",
            "save_file": "s_timeout.Civ5Save",
            "seed": 892001,
            "map_name": "Pangaea.lua",
            "difficulty": "king",
            "save_t": 240,
            "target_turn": 320,
            "sim_turns": 80,
            "plan_id": 0,
            "plan_name": "baseline",
            "is_baseline": True,
            "rng_seed": 101,
            "game_seed": 892001,
            "env": {"CIV5_FC_STRICT_AUDIT": "1", "CIV5_FULL_CONTROL_MASK": "1"},
        }
    ]
    script_src = runner._build_remote_runner_script(
        shard_idx=0,
        remote_save_dir=str(save_dir),
        remote_fct1_dir=str(fct1_dir),
        job_payloads=job_payload,
    )
    # Verify the script actually wraps run_job in try/finally rmtree
    assert "finally:" in script_src
    assert "shutil.rmtree(work, ignore_errors=True)" in script_src

    env = dict(os.environ)
    env["BCURR_SHM_ROOT"] = str(shm_root)
    proc = subprocess.run(
        [sys.executable, "-"],
        input=script_src,
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    # Subprocess MUST fail due to TimeoutExpired inside run_job
    assert proc.returncode != 0
    assert "TimeoutExpired" in proc.stderr
    # Crucially, the /dev/shm job workdir MUST be completely cleaned up (zero leaked files!)
    shard_shm = shm_root / "bcurr_0"
    leaked = list(shard_shm.iterdir()) if shard_shm.exists() else []
    assert leaked == [], f"Leaked /dev/shm workdirs after TimeoutExpired: {leaked}"


def test_infra_guard_p0_mid_reap_fresh_claim_and_gcloud_outage_resilience(tmp_path: Path) -> None:
    """Verify live claim re-check mid-reap AND gcloud outage preserving orphan tracking across polls."""
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cfg = harness.HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=runs / "lab_velocity_ledger.jsonl",
        experiments_path=runs / "experiments.jsonl",
        claims_dir=runs / "claims",
        queue_path=runs / "candidates.jsonl",
        state_path=runs / "harness_watchdog_state.json",
        decisions_path=runs / "harness_decisions.jsonl",
        orphan_vm_min_polls=2,
        orphan_vm_grace_min=9.0,
    )
    t0 = 1_765_800_000.0
    vms = [
        {"name": "civ5-rl-exp2", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "civ5-rl-exp3", "zone": "us-central1-b", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
    ]
    stopped: List[str] = []

    # Poll 1: both VMs start orphan grace timer
    harness.run_once(
        cfg, now_ts=t0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == []

    # Poll 2: transient gcloud failure (returns None) -> MUST NOT reset orphan timer!
    r_outage = harness.run_once(
        cfg, now_ts=t0 + 300.0, list_vms_fn=lambda _c: None,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert r_outage["vms_list_ok"] is False
    assert stopped == []

    # Poll 3 (after 10 min): exp2 gets stopped; DURING stop of exp2, a worker freshly claims exp3!
    # Live claim re-check MUST prevent exp3 from being stopped!
    def _stop_with_race(_c: harness.HarnessConfig, name: str, _z: Any) -> bool:
        stopped.append(name)
        if name == "civ5-rl-exp2":
            coord.claim_resource(
                cfg.claims_dir,
                "civ5-rl-exp3",
                owner="online_rl:racer",
                ttl_sec=1800.0,
                pid=os.getpid(),
                now_ts=t0 + 600.0,
            )
        return True

    r3 = harness.run_once(
        cfg, now_ts=t0 + 600.0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=_stop_with_race,
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert r3["reaped_vms"] == ["civ5-rl-exp2"]
    assert stopped == ["civ5-rl-exp2"]


def test_full_fleet_saturation_defaults_never_underprovision_cpus() -> None:
    """Structural anti-underprovisioning guard: all RL, factorial, and eval defaults must saturate the full Spot CPU fleet."""
    import fc_online_rl as online_rl
    import run_arch_factorial_2x2 as fac

    n_fleet = len(online_rl.DEFAULT_CPU_FLEET)
    assert n_fleet >= 24
    assert len(fleet.DEFAULT_FLEET) == n_fleet

    # 1. Online RL config & CLI default to ALL provisioned Spot CPU VMs + >=48 games/VM (physical core saturation)
    rl_cfg = online_rl.OnlineRLConfig()
    assert rl_cfg.cpu_vms == str(n_fleet)
    assert rl_cfg.games_per_vm >= 48

    rl_parser = online_rl.build_arg_parser()
    rl_args = rl_parser.parse_args(["run"])
    assert rl_args.cpu_vms == str(n_fleet)
    assert rl_args.games_per_vm >= 48

    # 2. 2x2 factorial defaults to parallel_arms=True across ALL 24 named VMs (6 disjoint VMs per arm, 0 idle spares)
    assert fac.DEFAULT_PARALLEL_ARMS is True
    assert fac.DEFAULT_CPU_VM_COUNT == n_fleet
    assert fac.DEFAULT_GAMES_PER_VM >= 48
    fac_cfg = fac.SharedFactorialConfig(frozen_anchor_sha256="a" * 64)
    default_vms = [v.strip() for v in fac_cfg.cpu_vms.split(",") if v.strip()]
    assert len(default_vms) == n_fleet
    arms = fac.build_factorial_2x2_arms(fac_cfg)
    shards, spares = fac.shard_cpu_vms_balanced(default_vms, arms)
    assert len(shards) == 4
    per_arm_counts = {aid: len(csv_str.split(",")) for aid, csv_str in shards.items()}
    assert set(per_arm_counts.values()) == {n_fleet // 4}
    assert spares == []

    # 3. Eval fleet CLI defaults to ALL provisioned Spot VMs (auto-capped to non-empty seed shards at runtime)
    eval_src = (REPO_ROOT / "scripts" / "fc_eval_fleet.py").read_text(encoding="utf-8")
    assert 'default=str(len(DEFAULT_FLEET))' in eval_src


def test_bug311_harness_hardening_isolates_warm_vms_and_registry_db(tmp_path: Path) -> None:
    """Bug #311: autouse fixture must isolate warm_vms.json and scientific_registry.db from live runs/."""
    assert fleet.DEFAULT_WARM_VMS_PATH.parent == tmp_path
    assert fleet.DEFAULT_REGISTRY_DB_PATH.parent == tmp_path
    assert fleet.DEFAULT_SPOT_HEALTH_PATH.parent == tmp_path
    assert fleet.DEFAULT_EXPERIMENT_LEDGER_PATH.parent == tmp_path
    assert fleet.load_warm_vms() == {}



