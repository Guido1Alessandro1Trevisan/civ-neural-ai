import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fc_controller_harness as harness
from fc_controller_harness import (
    HarnessConfig,
    LabSnapshot,
    _run_cmd,
    evaluate_triggers,
    format_intervention_message,
    inject_tmux_message,
    parse_ledger,
    parse_tmux_status,
    revive_tmux_civ_session,
    run_once,
    stop_gcp_worker_vm,
    stop_unclaimed_running_workers,
)
from fc_lab_coord import (
    claim_resource,
    enqueue_candidate,
    list_active_claims,
    main as coord_main,
    release_claim,
    renew_claim,
    summarize_candidate_queue,
    transition_candidate,
)


def _make_snap(**overrides) -> LabSnapshot:
    base = dict(
        now_ts=1_765_000_000.0,
        total_virgin_gates=4,
        failed_virgin_gates=2,
        recent_zero_promo_streak=0,
        minutes_since_last_promotion=15.0,
        screens_per_hr=8.5,
        virgin_evals_per_hr=3.0,
        total_spend_usd=10.0,
        running_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6"],
        terminated_cpu_vms=["v7", "v8"],
        unclaimed_idle_vms=["v7", "v8"],
        active_claims={},
        running_gpu_vms=["civ5-rl-learner"],
        queued_candidates=[],
        running_gates=[],
        active_subagents=5,
        active_tasks=2,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
    )
    base.update(overrides)
    return LabSnapshot(**base)


def test_atomic_claims_contention_expiry_and_release(tmp_path: Path):
    claims = tmp_path / "claims"
    now = 1_765_000_000.0
    assert claim_resource(claims, "civ5-rl-big-e5", "trackB", ttl_sec=600, now_ts=now) is True
    # Second owner blocked while live
    assert claim_resource(claims, "civ5-rl-big-e5", "trackC", ttl_sec=600, now_ts=now + 10) is False
    assert "civ5-rl-big-e5" in list_active_claims(claims, now_ts=now + 10)
    # Wrong owner cannot release
    assert release_claim(claims, "civ5-rl-big-e5", owner="trackC") is False
    # Expired lease automatically reclaimed
    assert claim_resource(claims, "civ5-rl-big-e5", "trackC", ttl_sec=600, now_ts=now + 700) is True
    assert list_active_claims(claims, now_ts=now + 710)["civ5-rl-big-e5"]["owner"] == "trackC"
    # Dead PID lease automatically reclaimed even before TTL
    assert claim_resource(claims, "civ5-rl-exp2", "dead_track", ttl_sec=3600, pid=999_999, now_ts=now) is True
    assert claim_resource(claims, "civ5-rl-exp2", "live_track", ttl_sec=600, pid=os.getpid(), now_ts=now + 5) is True
    assert release_claim(claims, "civ5-rl-exp2", owner="live_track") is True


def test_candidate_promotion_queue_handoff_preserves_hashes(tmp_path: Path):
    q = tmp_path / "candidates.jsonl"
    ckpt = tmp_path / "soup6.cvfc"
    ckpt.write_bytes(b"cvfc_v1_payload_bytes")
    rec = enqueue_candidate(
        q,
        candidate_id="soup6_conservative_all5",
        checkpoint_path=str(ckpt),
        engine_sha256="610ea0d8fdfc",
        baseline_id="cf_trade_plus_sci_safe_c6",
        seed_panel="899501..899518",
        screen_metrics={"peace_dBkr": -7.3, "caps": "+4/-1", "wins": "+3/-0"},
    )
    assert len(rec["checkpoint_sha256"]) == 16
    s1 = summarize_candidate_queue(q)
    assert len(s1["queued"]) == 1 and len(s1["running"]) == 0

    t1 = transition_candidate(q, "soup6_conservative_all5", "running_virgin", owner="track6")
    assert t1["checkpoint_sha256"] == rec["checkpoint_sha256"]
    assert t1["engine_sha256"] == "610ea0d8fdfc"
    s2 = summarize_candidate_queue(q)
    assert len(s2["queued"]) == 0 and len(s2["running"]) == 1

    transition_candidate(q, "soup6_conservative_all5", "promoted", owner="track6")
    s3 = summarize_candidate_queue(q)
    assert s3["promoted"] == ["soup6_conservative_all5"]


def test_parse_ledger_strict_gate_typing_and_deduplication(tmp_path: Path):
    now = 1_765_000_000.0
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {"wave_id": "virgin_gate_w1", "record_type": "virgin_gate", "candidate": "c1", "timestamp_unix": now - 7000, "compute_usd": 1.0, "confirmed_improvement": True},
        {"wave_id": "virgin_gate_w2", "record_type": "virgin_gate", "candidate": "c2", "timestamp_unix": now - 5400, "compute_usd": 1.5, "confirmed_improvement": False},
        # Duplicate row for same (candidate, wave_id) must NOT double-count!
        {"wave_id": "virgin_gate_w2", "record_type": "virgin_gate", "candidate": "c2", "timestamp_unix": now - 5390, "compute_usd": 0.0, "confirmed_improvement": False},
        # Diagnostics, GPU triage, and fast screens must NOT inflate virgin gate count or streak!
        {"wave_id": "gate0_v21_vs_v22_engine", "candidate": "v22_armD", "timestamp_unix": now - 4000, "compute_usd": 0.28, "confirmed_improvement": False},
        {"wave_id": "s03_gpu_triage12", "record_type": "gpu_triage", "candidate": "sweep", "timestamp_unix": now - 3000, "compute_usd": 0.14},
        {"wave_id": "fs05_soup6", "record_type": "fast_screen", "candidate": "soup6", "timestamp_unix": now - 600, "compute_usd": 0.07},
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = parse_ledger(ledger, now_ts=now)
    assert out["total_virgin_gates"] == 2
    assert out["failed_virgin_gates"] == 1
    assert out["recent_zero_promo_streak"] == 1
    assert out["screens_per_hr"] >= 0.5


def test_promotion_queue_priority_and_mid_gate_interrupt_suppression(tmp_path: Path):
    cfg = HarnessConfig(
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    now = 1_765_000_000.0

    # 1. Queued winner + 0 running gates -> fires PROMOTION_QUEUE_IDLE
    snap_q = _make_snap(
        now_ts=now,
        queued_candidates=[{"candidate_id": "soup6", "state": "queued_virgin"}],
        running_gates=[],
    )
    trigs_q = evaluate_triggers(snap_q, {"last_fired": {"COUNCIL_BACKSTOP": now}, "last_audited_failed_gates": 2}, cfg)
    assert [t["kind"] for t in trigs_q] == ["PROMOTION_QUEUE_IDLE"]

    # 2. Virgin gate actively running -> SUPPRESSES PLATEAU_BREAKER and COUNCIL interrupts!
    snap_running = _make_snap(
        now_ts=now,
        failed_virgin_gates=5,
        recent_zero_promo_streak=5,
        minutes_since_last_promotion=200.0,
        queued_candidates=[{"candidate_id": "s06", "state": "queued_virgin"}],
        running_gates=[{"candidate_id": "soup6", "state": "running_virgin"}],
    )
    trigs_suppressed = evaluate_triggers(snap_running, {"last_fired": {}, "last_audited_failed_gates": 2}, cfg)
    assert trigs_suppressed == []

    # 3. Single failed gate does NOT spam the 3-model council (most candidates should lose!)
    snap_one_fail = _make_snap(
        now_ts=now + 600.0,
        failed_virgin_gates=3,
        recent_zero_promo_streak=3,
        minutes_since_last_promotion=130.0,
        running_gates=[],
    )
    assert evaluate_triggers(snap_one_fail, {"last_fired": {"COUNCIL_BACKSTOP": now}, "last_audited_failed_gates": 2}, cfg) == []

    # 4. Once >=3 screen winners fail virgin gates (screen->virgin disconnect) -> diagnostic PLATEAU_BREAKER + codex!
    snap_failed = _make_snap(
        now_ts=now + 600.0,
        failed_virgin_gates=5,
        recent_zero_promo_streak=5,
        minutes_since_last_promotion=130.0,
        running_gates=[],
    )
    injected = []
    res = run_once(
        cfg,
        snapshot_fn=lambda _: snap_failed,
        inject_fn=lambda s, m: injected.append((s, m)),
        peer_critique_fn=lambda s, tr, c: {"codex": "/tmp/mock_codex.md"},
    )
    assert res["injected"] is True
    assert [t["kind"] for t in res["triggers"]] == ["PLATEAU_BREAKER"]
    assert "codex=/tmp/mock_codex.md" in res["message"]

    # Hard budget floor ($20 remaining out of $250) disables all triggers
    broke_snap = _make_snap(total_spend_usd=231.0, queued_candidates=[{"candidate_id": "x"}])
    assert evaluate_triggers(broke_snap, {"last_fired": {}}, cfg) == []


def test_claim_aware_underutilization_and_shell_task_masking():
    cfg = HarnessConfig()
    now = 1_765_000_000.0
    state = {"last_fired": {"COUNCIL_BACKSTOP": now}, "last_audited_failed_gates": 2}

    # 7 terminated VMs, but 5 are claimed -> only 2 unclaimed -> NO false alarm!
    snap_claimed = _make_snap(
        now_ts=now,
        active_subagents=2,
        active_tasks=4,
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
        unclaimed_idle_vms=["v6", "v7"],
        active_claims={f"v{i}": {"owner": "trackB"} for i in range(1, 6)},
    )
    assert evaluate_triggers(snap_claimed, state, cfg) == []

    # 7 UNCLAIMED idle VMs + only 2 subagents (even with 4 shell tasks) -> FIRES UNDERUTILIZATION!
    snap_unclaimed = _make_snap(
        now_ts=now,
        active_subagents=2,
        active_tasks=4,
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
        unclaimed_idle_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
    )
    trigs = evaluate_triggers(snap_unclaimed, state, cfg)
    assert [t["kind"] for t in trigs] == ["UNDERUTILIZATION"]


def test_parse_tmux_status():
    active_pane = "esc to cancel   Gemini 4 Neon · high · 3 subagent(s) · 2 task(s) · /tasks"
    p = parse_tmux_status(active_pane)
    assert p["active_subagents"] == 3
    assert p["active_tasks"] == 2
    assert p["controller_idle_at_prompt"] is False

    idle_pane = ">\n──────────────────────────────────────────\nGemini 4 Neon · high"
    p2 = parse_tmux_status(idle_pane)
    assert p2["controller_idle_at_prompt"] is True


def test_dead_session_stops_orphans_and_auto_revives_with_cooldown(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    revive_calls = []
    r1 = run_once(
        cfg,
        session_alive_fn=lambda _: False,
        cleanup_orphans_fn=lambda _: ["civ5-rl-big-e4"],
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert r1["session_missing"] is True
    assert r1["stopped_orphans"] == ["civ5-rl-big-e4"]
    assert r1["injected"] is True
    assert len(revive_calls) == 1

    # Immediate second dead-session check respects 15-min revive cooldown (no boot-loop!)
    r2 = run_once(
        cfg,
        session_alive_fn=lambda _: False,
        cleanup_orphans_fn=lambda _: [],
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert r2["injected"] is False
    assert len(revive_calls) == 1
    # AUTO_REVIVE trigger MUST be a dict (never a bare string) so main()'s [t['kind'] ...] works!
    assert isinstance(r1["triggers"], list) and len(r1["triggers"]) == 1
    assert isinstance(r1["triggers"][0], dict)
    assert r1["triggers"][0]["kind"] == "AUTO_REVIVE"
    assert r1["triggers"][0]["priority"] == 0
    assert isinstance(r1["triggers"][0]["reason"], str) and r1["triggers"][0]["reason"]


def test_flock_atomic_claim_and_renew_claim_api_and_cli(tmp_path: Path, capsys):
    claims = tmp_path / "claims"
    now = 1_765_000_000.0

    # Concurrent claim race under flock: strictly 1 winner across 12 competing threads
    results = []
    barrier = threading.Barrier(12)

    def _worker(idx: int) -> None:
        barrier.wait()
        ok = claim_resource(claims, "civ5-rl-exp3", f"track_{idx}", ttl_sec=300, now_ts=now)
        results.append((idx, ok))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [idx for idx, ok in results if ok]
    assert len(winners) == 1
    assert (claims / ".claims.lock").exists()
    winner_owner = f"track_{winners[0]}"
    active = list_active_claims(claims, now_ts=now + 10)
    assert active["civ5-rl-exp3"]["owner"] == winner_owner
    orig_exp = active["civ5-rl-exp3"]["expires_ts"]

    # Wrong owner cannot renew
    assert renew_claim(claims, "civ5-rl-exp3", "wrong_owner", ttl_sec=1800, now_ts=now + 50) is False
    # Correct owner extends lease atomically
    assert renew_claim(claims, "civ5-rl-exp3", winner_owner, ttl_sec=1800, now_ts=now + 50) is True
    active2 = list_active_claims(claims, now_ts=now + 60)
    assert active2["civ5-rl-exp3"]["expires_ts"] > orig_exp
    assert active2["civ5-rl-exp3"]["expires_ts"] == pytest.approx(now + 50 + 1800)

    # Already-expired lease cannot be renewed
    assert renew_claim(claims, "civ5-rl-exp3", winner_owner, ttl_sec=1800, now_ts=now + 5000) is False

    # CLI subcommand: claim -> renew -> release
    rc_claim = coord_main(["--claims-dir", str(claims), "claim", "civ5-rl-big-w4", "--owner", "cli_track", "--ttl", "300"])
    assert rc_claim == 0
    capsys.readouterr()
    rc_renew_bad = coord_main(["--claims-dir", str(claims), "renew", "civ5-rl-big-w4", "--owner", "other", "--ttl", "900"])
    assert rc_renew_bad == 1
    capsys.readouterr()
    rc_renew_ok = coord_main(["--claims-dir", str(claims), "renew", "civ5-rl-big-w4", "--owner", "cli_track", "--ttl", "900"])
    assert rc_renew_ok == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json == {"renewed": True, "resource": "civ5-rl-big-w4", "owner": "cli_track"}


def test_main_auto_revive_log_formatting_no_typeerror(tmp_path: Path, monkeypatch, capsys):
    """Regression test for main:781 TypeError when AUTO_REVIVE returned a bare string."""
    monkeypatch.setattr(harness, "tmux_session_alive", lambda _: False)
    monkeypatch.setattr(harness, "stop_unclaimed_running_workers", lambda _: ["civ5-rl-exp2"])
    monkeypatch.setattr(harness, "revive_tmux_civ_session", lambda _: True)

    rc = harness.main([
        "--once",
        "--ledger", str(tmp_path / "l.jsonl"),
        "--claims-dir", str(tmp_path / "claims"),
        "--queue-path", str(tmp_path / "candidates.jsonl"),
        "--state", str(tmp_path / "state.json"),
        "--decisions", str(tmp_path / "decisions.jsonl"),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "ERROR:" not in captured.err
    assert "triggers=['AUTO_REVIVE']" in captured.out
    assert "injected=True" in captured.out


def test_frozen_pane_esc_then_kill_cleanup_and_revive(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    t0 = 1_765_000_000.0
    esc_calls = []
    kill_calls = []
    cleanup_calls = []
    revive_calls = []

    def _snap(ts: float, pane: str = "stuck modal: press esc", running_gates=None):
        return _make_snap(
            now_ts=ts,
            pane_tail=pane,
            running_cpu_vms=[],
            running_gpu_vms=[],
            running_gates=running_gates or [],
            active_subagents=4,
            total_spend_usd=10.0,
        )

    # Pre-seed council backstop so ordinary triggers stay quiet
    cfg.state_path.write_text(
        json.dumps({"last_fired": {"COUNCIL_BACKSTOP": t0}, "last_audited_failed_gates": 2}),
        encoding="utf-8",
    )

    # Poll 1 (t0): baseline progress recorded
    r1 = run_once(cfg, snapshot_fn=lambda _: _snap(t0), send_esc_fn=lambda s: (esc_calls.append(s) or True))
    assert r1["triggers"] == []
    assert esc_calls == []

    # Poll 2 (t0 + 25m): under 30m threshold -> no Esc
    r2 = run_once(cfg, snapshot_fn=lambda _: _snap(t0 + 25 * 60), send_esc_fn=lambda s: (esc_calls.append(s) or True))
    assert r2["triggers"] == []
    assert esc_calls == []

    # Poll 3 (t0 + 45m, WITH running_gates > 0): under 60m gate threshold -> no Esc!
    r3 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0 + 45 * 60, running_gates=[{"candidate_id": "c1", "state": "running_virgin"}]),
        send_esc_fn=lambda s: (esc_calls.append(s) or True),
    )
    assert r3["triggers"] == []
    assert esc_calls == []

    # Poll 4 (t0 + 31m, NO running gates): > 30m unchanged -> sends Esc ONCE (no kill/revive yet!)
    r4 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0 + 31 * 60),
        send_esc_fn=lambda s: (esc_calls.append(s) or True),
        kill_session_fn=lambda s: (kill_calls.append(s) or True),
        cleanup_orphans_fn=lambda _: (cleanup_calls.append(1) or ["civ5-rl-exp4"]),
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert [t["kind"] for t in r4["triggers"]] == ["FROZEN_ESC"]
    assert r4["frozen_action"] == "esc_sent"
    assert len(esc_calls) == 1
    assert kill_calls == [] and revive_calls == []

    # Poll 5 (t0 + 36m): STILL unchanged after Esc -> kills civ, stops unclaimed workers, revives civ!
    r5 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0 + 36 * 60),
        send_esc_fn=lambda s: (esc_calls.append(s) or True),
        kill_session_fn=lambda s: (kill_calls.append(s) or True),
        cleanup_orphans_fn=lambda _: (cleanup_calls.append(1) or ["civ5-rl-exp4"]),
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert [t["kind"] for t in r5["triggers"]] == ["AUTO_REVIVE"]
    assert r5["frozen_action"] == "revived"
    assert r5["stopped_orphans"] == ["civ5-rl-exp4"]
    assert len(kill_calls) == 1
    assert len(cleanup_calls) == 1
    assert len(revive_calls) == 1

    # Verify if Esc unsticks the pane (pane_tail changes), frozen_esc_sent resets and no kill occurs
    cfg2 = HarnessConfig(
        repo_dir=tmp_path / "rec",
        ledger_path=tmp_path / "rec" / "l.jsonl",
        claims_dir=tmp_path / "rec" / "claims",
        queue_path=tmp_path / "rec" / "candidates.jsonl",
        state_path=tmp_path / "rec" / "s.json",
        decisions_path=tmp_path / "rec" / "d.jsonl",
    )
    cfg2.state_path.parent.mkdir(parents=True, exist_ok=True)
    cfg2.state_path.write_text(
        json.dumps({"last_fired": {"COUNCIL_BACKSTOP": t0}, "last_audited_failed_gates": 2}),
        encoding="utf-8",
    )
    kills2 = []
    run_once(cfg2, snapshot_fn=lambda _: _snap(t0, pane="modal"), send_esc_fn=lambda _: True)
    r_esc = run_once(cfg2, snapshot_fn=lambda _: _snap(t0 + 35 * 60, pane="modal"), send_esc_fn=lambda _: True)
    assert r_esc["frozen_action"] == "esc_sent"
    r_unstuck = run_once(
        cfg2,
        snapshot_fn=lambda _: _snap(t0 + 40 * 60, pane="normal prompt working..."),
        kill_session_fn=lambda s: (kills2.append(s) or True),
    )
    assert kills2 == []
    assert "frozen_action" not in r_unstuck


def test_live_orphan_vm_reaper_strict_prefix_grace_and_verified_stop(tmp_path: Path, monkeypatch):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    t0 = 1_765_000_000.0
    cfg.state_path.write_text(
        json.dumps({"last_fired": {"COUNCIL_BACKSTOP": t0}, "last_audited_failed_gates": 2}),
        encoding="utf-8",
    )
    stopped_calls = []

    def fake_stop(c: HarnessConfig, vm: str) -> bool:
        stopped_calls.append(vm)
        return True

    def _snap(ts: float):
        return _make_snap(
            now_ts=ts,
            pane_tail=f"working {ts}",
            running_cpu_vms=["civ5-rl-exp2", "civ5-rl-exp3", "civ5-controller", "prod-db-server"],
            running_gpu_vms=["civ5-rl-learner", "non-civ-gpu"],
            active_claims={"civ5-rl-exp3": {"owner": "trackB"}},
        )

    # Poll 1 (t0): starts tracking unclaimed civ5-rl-* ONLY (ignores non-civ & claimed VMs)
    r1 = run_once(cfg, snapshot_fn=lambda _: _snap(t0), stop_vm_fn=fake_stop)
    assert r1["stopped_orphans"] == []
    assert stopped_calls == []
    st1 = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert set(st1["unclaimed_running_since"].keys()) == {"civ5-rl-exp2", "civ5-rl-learner"}

    # Poll 2 (t0 + 5 min): < 9 min grace -> STILL not stopped
    r2 = run_once(cfg, snapshot_fn=lambda _: _snap(t0 + 300), stop_vm_fn=fake_stop)
    assert r2["stopped_orphans"] == []
    assert stopped_calls == []

    # Poll 3 (t0 + 10 min): >= 2 polls AND >= 9 min -> stops ONLY unclaimed civ5-rl-* VMs!
    r3 = run_once(cfg, snapshot_fn=lambda _: _snap(t0 + 600), stop_vm_fn=fake_stop)
    assert sorted(r3["stopped_orphans"]) == ["civ5-rl-exp2", "civ5-rl-learner"]
    assert "prod-db-server" not in stopped_calls
    assert "civ5-controller" not in stopped_calls
    assert "non-civ-gpu" not in stopped_calls
    assert "civ5-rl-exp3" not in stopped_calls

    # Verify stop_gcp_worker_vm checks exit code AND verifies status before returning True
    assert stop_gcp_worker_vm(cfg, "prod-db-server", zone="us-central1-a") is False
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="permission denied"),
    )
    assert stop_gcp_worker_vm(cfg, "civ5-rl-exp2", zone="us-central1-a") is False

    # Exit code 0 but describe still reports RUNNING -> MUST return False!
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="RUNNING\n", stderr=""),
    )
    assert stop_gcp_worker_vm(cfg, "civ5-rl-exp2", zone="us-central1-a") is False

    # Exit code 0 and describe reports TERMINATED -> returns True!
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="TERMINATED\n", stderr=""),
    )
    assert stop_gcp_worker_vm(cfg, "civ5-rl-exp2", zone="us-central1-a") is True

    # stop_unclaimed_running_workers skips non-civ5-rl-* VMs too
    list_json = json.dumps([
        {"name": "civ5-controller", "zone": "projects/p/zones/us-central1-a"},
        {"name": "prod-web-1", "zone": "projects/p/zones/us-central1-a"},
        {"name": "civ5-rl-big-e1", "zone": "projects/p/zones/us-east1-b"},
    ])
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=20: list_json)
    seen_stops = []
    res_stopped = stop_unclaimed_running_workers(
        cfg,
        stop_vm_fn=lambda c, n, z: (seen_stops.append((n, z)) or True),
    )
    assert res_stopped == ["civ5-rl-big-e1"]
    assert seen_stops == [("civ5-rl-big-e1", "us-east1-b")]


def test_budget_floor_live_burn_and_blocks_revive_while_reaping_orphans(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
        total_budget_usd=250.0,
        budget_reserve_usd=20.0,
    )
    t0 = 1_765_000_000.0
    # Start near floor ($225 live burn) with 10 CPU ($6.50/hr) + 1 GPU ($3.67/hr) = $10.17/hr
    cfg.state_path.write_text(
        json.dumps({"estimated_live_burn_usd": 225.0, "last_poll_ts": t0, "last_fired": {"COUNCIL_BACKSTOP": t0}}),
        encoding="utf-8",
    )
    injected = []
    reaped = []
    # 1 hour later -> live burn becomes $235.17 -> remaining $14.83 <= $20 floor!
    snap_over = _make_snap(
        now_ts=t0 + 3600.0,
        total_spend_usd=5.0,  # Ledger lags far behind live burn!
        running_cpu_vms=[f"civ5-rl-big-e{i}" for i in range(10)],
        running_gpu_vms=["civ5-rl-learner"],
        queued_candidates=[{"candidate_id": "winner1", "state": "queued_virgin"}],
        pane_tail="progress",
    )
    # Seed unclaimed_running_since so live orphan reaper ALSO proves it runs under budget lock
    st = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    st["unclaimed_running_since"] = {"civ5-rl-big-e0": t0}
    cfg.state_path.write_text(json.dumps(st), encoding="utf-8")

    r_live = run_once(
        cfg,
        snapshot_fn=lambda _: snap_over,
        inject_fn=lambda s, m: injected.append(m),
        stop_vm_fn=lambda c, vm: (reaped.append(vm) or True),
    )
    assert r_live["budget_blocked"] is True
    assert r_live["triggers"] == []  # Budget guard blocks PROMOTION_QUEUE_IDLE spend trigger!
    assert injected == []
    assert "civ5-rl-big-e0" in r_live["stopped_orphans"]  # Orphan cleanup STILL runs!
    assert r_live["snapshot"]["estimated_live_burn_usd"] == pytest.approx(225.0 + 10 * 0.65 + 3.67, abs=1e-3)

    # Dead session when budget remaining <= $20: orphan cleanup STILL runs, revive is BLOCKED!
    revive_calls = []
    r_dead = run_once(
        cfg,
        session_alive_fn=lambda _: False,
        cleanup_orphans_fn=lambda _: ["civ5-rl-learner"],
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert r_dead["session_missing"] is True
    assert r_dead["budget_blocked"] is True
    assert r_dead["stopped_orphans"] == ["civ5-rl-learner"]
    assert r_dead["injected"] is False
    assert r_dead["triggers"] == []
    assert revive_calls == []


def test_critique_inject_failure_cooldown_prevents_peer_spam(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    t0 = 1_765_000_000.0
    peer_calls = []

    def _snap(ts: float):
        return _make_snap(
            now_ts=ts,
            pane_tail=f"active {ts}",
            failed_virgin_gates=5,
            recent_zero_promo_streak=5,
            minutes_since_last_promotion=150.0,
            running_gates=[],
            running_cpu_vms=[],
            running_gpu_vms=[],
        )

    def _boom_inject(session: str, msg: str) -> None:
        raise RuntimeError("tmux paste-buffer failed")

    # Tick 1: PLATEAU_BREAKER runs peer critique, then tmux inject fails -> must NOT crash & MUST persist COUNCIL_ATTEMPT!
    r1 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0),
        peer_critique_fn=lambda s, tr, c: (peer_calls.append(s.now_ts) or {"codex": "/tmp/c.md"}),
        inject_fn=_boom_inject,
    )
    assert r1["injected"] is False
    assert "tmux paste-buffer failed" in r1["inject_error"]
    assert len(peer_calls) == 1
    persisted = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert persisted["last_fired"]["COUNCIL_ATTEMPT"] == t0

    # Tick 2 (5 min later): COUNCIL_ATTEMPT cooldown prevents re-calling Claude/Codex!
    r2 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0 + 300.0),
        peer_critique_fn=lambda s, tr, c: (peer_calls.append(s.now_ts) or {"codex": "/tmp/c2.md"}),
        inject_fn=_boom_inject,
    )
    assert r2["triggers"] == []
    assert len(peer_calls) == 1


def test_run_cmd_timeout_safety_and_hardened_tmux_helpers(tmp_path: Path, monkeypatch, capsys):
    # _run_cmd catches TimeoutExpired cleanly and logs warning to stderr
    def _raise_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd=a[0], timeout=kw.get("timeout", 20))

    monkeypatch.setattr(harness.subprocess, "run", _raise_timeout)
    assert _run_cmd(["gcloud", "compute", "instances", "list"], timeout=5) == ""
    assert "timed out" in capsys.readouterr().err

    # inject_tmux_message uses NamedTemporaryFile + `-b watchdog` + timeout=10 and cleans temp file
    recorded_cmds = []
    seen_tmp_files = []

    def _fake_tmux_run(cmd, **kw):
        recorded_cmds.append((list(cmd), kw.get("timeout")))
        if cmd[:4] == ["tmux", "load-buffer", "-b", "watchdog"]:
            seen_tmp_files.append(Path(cmd[4]))
            assert Path(cmd[4]).read_text(encoding="utf-8") == "hello watchdog"
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(harness.subprocess, "run", _fake_tmux_run)
    monkeypatch.setattr(harness.time, "sleep", lambda _: None)
    inject_tmux_message("civ", "hello watchdog")
    assert len(recorded_cmds) == 3
    assert recorded_cmds[0][0][:4] == ["tmux", "load-buffer", "-b", "watchdog"]
    assert recorded_cmds[0][1] == 10
    assert recorded_cmds[1][0] == ["tmux", "paste-buffer", "-b", "watchdog", "-t", "civ"]
    assert recorded_cmds[1][1] == 10
    assert recorded_cmds[2][0] == ["tmux", "send-keys", "-t", "civ", "Enter"]
    assert recorded_cmds[2][1] == 10
    assert len(seen_tmp_files) == 1 and not seen_tmp_files[0].exists()

    # revive_tmux_civ_session polls capture-pane, sends Esc on splash modal, and injects once `>` appears
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(harness.shutil, "which", lambda name: str(fake_agy) if name == "agy" else None)
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    panes = iter(["Welcome to agy! Press Esc to dismiss", ">\nGemini 4 Neon · high"])
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=20: next(panes, ">\n"))
    esc_sent = []
    injected_msgs = []
    monkeypatch.setattr(harness, "send_tmux_escape", lambda s: (esc_sent.append(s) or True))
    monkeypatch.setattr(harness, "inject_tmux_message", lambda s, m: injected_msgs.append((s, m)))
    cfg = HarnessConfig(repo_dir=tmp_path)
    assert revive_tmux_civ_session(cfg, ready_timeout_sec=5.0, poll_interval_sec=0.01) is True
    assert esc_sent == ["civ"]
    assert len(injected_msgs) == 1 and injected_msgs[0][0] == "civ"
