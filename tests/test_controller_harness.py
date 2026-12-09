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
    build_council_evidence_bundle,
    evaluate_triggers,
    format_intervention_message,
    inject_tmux_message,
    parse_ledger,
    parse_three_lens_findings,
    parse_tmux_status,
    revive_tmux_civ_session,
    run_6h_self_profile,
    run_external_peer_critique,
    run_once,
    stop_gcp_worker_vm,
    stop_unclaimed_running_workers,
)
from fc_lab_coord import (
    claim_redteam_action,
    claim_resource,
    enqueue_candidate,
    falsify_redteam_action,
    list_active_claims,
    list_redteam_actions,
    main as coord_main,
    open_redteam_action,
    release_claim,
    renew_claim,
    summarize_candidate_queue,
    transition_candidate,
    verify_redteam_action,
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

    # 7 UNCLAIMED idle VMs + only 2 subagents: UNDERUTILIZATION busywork trigger retired (Point 8) ->
    # replaced by LEARNING_VELOCITY_STALL (fires only on >=$5 spend with 0 confirmed improvements).
    snap_unclaimed = _make_snap(
        now_ts=now,
        active_subagents=2,
        active_tasks=4,
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
        unclaimed_idle_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
    )
    assert evaluate_triggers(snap_unclaimed, state, cfg) == []

    snap_stall = _make_snap(
        now_ts=now,
        active_subagents=2,
        spend_since_last_confirmed_usd=6.0,
        confirmed_improvements=0,
    )
    trigs = evaluate_triggers(snap_stall, state, cfg)
    assert [t["kind"] for t in trigs] == ["LEARNING_VELOCITY_STALL"]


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
    # (Point 8 may emit REFEREE_AUDIT_DUE pre-gate, never FROZEN_ESC/FROZEN_KILL.)
    r3 = run_once(
        cfg,
        snapshot_fn=lambda _: _snap(t0 + 45 * 60, running_gates=[{"candidate_id": "c1", "state": "running_virgin"}]),
        send_esc_fn=lambda s: (esc_calls.append(s) or True),
    )
    assert all(not t["kind"].startswith("FROZEN_") for t in r3["triggers"])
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
    # Start near floor ($225 live burn) with 10 fallback CPU ($0.52/hr) + 1 fallback GPU ($0.85/hr) + $0.29/hr fixed = $6.34/hr
    cfg.state_path.write_text(
        json.dumps({"estimated_live_burn_usd": 225.0, "last_poll_ts": t0, "last_fired": {"COUNCIL_BACKSTOP": t0}}),
        encoding="utf-8",
    )
    injected = []
    reaped = []
    # 1 hour later -> live burn becomes $231.34 -> remaining $18.66 <= $20 floor!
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
    assert r_live["snapshot"]["estimated_live_burn_usd"] == pytest.approx(225.0 + 10 * 0.52 + 0.85 + 0.29, abs=1e-3)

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


def test_parse_ledger_est_usd_wall_s_and_structural_metrics(tmp_path: Path):
    now = 1_765_000_000.0
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {
            "wave_id": "virgin_gate_w10",
            "record_type": "virgin_gate",
            "candidate": "c10",
            "timestamp_unix": now - 5000,
            "est_usd": 3.25,
            "wall_s": 900.0,
            "confirmed_improvement": False,
            "anchor_mode": "frozen_ref",
            "paradigm_family": "offline_1step_frozen_ref",
            "val_mean_sub_kl": 0.012,
            "net_wins": 1,
            "eval_waste_frac": 0.35,
        },
        {
            "wave_id": "virgin_gate_w11",
            "record_type": "virgin_gate",
            "candidate": "c11",
            "timestamp_unix": now - 4000,
            "compute_usd": 0.0,
            "est_usd": 4.75,
            "wall_s": 1200.0,
            "confirmed_improvement": False,
            "anchor_mode": "frozen_ref",
            "val_mean_sub_kl": 0.018,
            "net_wins": -2,
            "eval_waste_frac": 0.41,
        },
        {
            "wave_id": "virgin_gate_w12",
            "record_type": "virgin_gate",
            "candidate": "c12",
            "timestamp_unix": now - 3000,
            "cost_usd": 2.00,
            "wall_minutes": 10.0,
            "confirmed_improvement": False,
            "paradigm_family": "offline_1step_frozen_ref",
            "val_mean_sub_kl": 0.022,
            "net_wins": 0,
            "eval_waste_frac": 0.38,
        },
        {
            "wave_id": "virgin_gate_w13",
            "record_type": "virgin_gate",
            "candidate": "c13",
            "timestamp_unix": now - 2000,
            "actual_usd": 5.00,
            "wall_s": 600.0,
            "confirmed_improvement": False,
            "anchor_mode": "frozen_ref",
            "val_mean_sub_kl": 0.025,
            "net_wins": -1,
            "eval_waste_frac": 0.34,
        },
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = parse_ledger(ledger, now_ts=now)
    assert out["total_spend_usd"] == pytest.approx(15.0)
    assert out["total_wall_minutes"] == pytest.approx(15.0 + 20.0 + 10.0 + 10.0)
    assert out["consecutive_frozen_ref_fails"] == 4
    assert out["consecutive_micro_step_fails"] == 4
    assert out["median_val_kl"] == pytest.approx(0.02, abs=1e-4)
    assert out["mean_eval_waste_frac"] == pytest.approx((0.35 + 0.41 + 0.38 + 0.34) / 4.0, abs=1e-4)
    assert out["recent_eval_waste_samples"] == 4


def test_redteam_actions_lifecycle_dedupe_verify_falsify_and_enqueue_gate(tmp_path: Path):
    actions = tmp_path / "redteam_actions.jsonl"
    ledger = tmp_path / "lab_velocity_ledger.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    q = tmp_path / "candidates.jsonl"
    t0 = 1_765_000_000.0

    # Open P0 (due +5400s) and verify 6h dedupe by normalized finding hash
    a1 = open_redteam_action(
        actions,
        source="codex",
        priority="P0",
        category="PARADIGM",
        finding="Switch off frozen_ref KL anchor in scripts/fc_real_bnw_rl.py:218",
        source_ref="runs/council_critiques/c1.md",
        waves_at_open=12,
        now_ts=t0,
    )
    assert a1["state"] == "OPEN"
    assert a1["due_ts"] == pytest.approx(t0 + 5400.0)

    # Whitespace/case variant within 6h dedupes cleanly to same action_id
    a1_dup = open_redteam_action(
        actions,
        source="claude",
        priority="P0",
        category="PARADIGM",
        finding="  switch OFF   frozen_ref kl anchor in scripts/fc_real_bnw_rl.py:218 ",
        now_ts=t0 + 1000.0,
    )
    assert a1_dup["action_id"] == a1["action_id"]

    # P1 gets +10800s due_ts
    a2 = open_redteam_action(
        actions,
        source="harness_trigger",
        priority="P1",
        category="SYSTEMS",
        finding="Cut eval sync overhead below 20%",
        now_ts=t0,
    )
    assert a2["due_ts"] == pytest.approx(t0 + 10800.0)

    # Overdue P0 blocks offline_1step_frozen_ref enqueue without override_reason
    with pytest.raises(ValueError, match="overdue P0"):
        enqueue_candidate(
            q,
            candidate_id="frozen_cand_blocked",
            checkpoint_path="/tmp/c.cvfc",
            engine_sha256="abc123",
            baseline_id="armD",
            paradigm_family="offline_1step_frozen_ref",
            actions_path=actions,
            now_ts=t0 + 6000.0,
        )

    # Explicit override_reason permits enqueue but logs BYPASS_ATTEMPT note
    rec_bypass = enqueue_candidate(
        q,
        candidate_id="frozen_cand_override",
        checkpoint_path="/tmp/c.cvfc",
        engine_sha256="abc123",
        baseline_id="armD",
        paradigm_family="offline_1step_frozen_ref",
        actions_path=actions,
        override_reason="emergency diagnostic control",
        now_ts=t0 + 6000.0,
    )
    assert rec_bypass["bypass_attempt"] is True
    assert "BYPASS_ATTEMPT" in rec_bypass["note"]

    # Claim -> Verify fails without real commit/artifact/ledger_wave
    claimed = claim_redteam_action(actions, a1["action_id"], owner="track2", plan="Moving anchor PR", now_ts=t0 + 100.0)
    assert claimed["state"] == "IN_PROGRESS" and claimed["owner"] == "track2"
    with pytest.raises(ValueError, match="Cannot verify action"):
        verify_redteam_action(actions, a1["action_id"], commit="deadbeefdeadbeef", artifact=str(tmp_path / "missing.txt"))

    # Verify with non-empty artifact & real ledger_wave succeeds
    art = tmp_path / "proof.json"
    art.write_text('{"ok": true}\n', encoding="utf-8")
    ledger.write_text(json.dumps({"wave_id": "wave99_moving_anchor"}) + "\n", encoding="utf-8")
    verified = verify_redteam_action(
        actions,
        a1["action_id"],
        commit="HEAD",
        artifact=str(art),
        ledger_wave="wave99_moving_anchor",
        ledger_path=ledger,
        delta={"elo": +42},
        note="Verified end-to-end",
        now_ts=t0 + 200.0,
    )
    assert verified["state"] == "VERIFIED"
    assert any(v.startswith("artifact:") for v in verified["verified_via"])
    assert any(v.startswith("ledger_wave:") for v in verified["verified_via"])
    assert any(v.startswith("commit:") for v in verified["verified_via"])

    # Falsify a2 appends FALSIFIED to hypotheses.jsonl and marks action FALSIFIED
    falsified = falsify_redteam_action(
        actions,
        a2["action_id"],
        mechanism_tag="sync_overhead_claim",
        summary="Measured sync overhead was only 4%",
        evidence="runs/eval_profile.json",
        hypotheses_path=hyp,
        now_ts=t0 + 300.0,
    )
    assert falsified["state"] == "FALSIFIED"
    hyp_rows = [json.loads(line) for line in hyp.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(hyp_rows) == 1 and hyp_rows[0]["verdict"] == "FALSIFIED"
    assert hyp_rows[0]["mechanism_tag"] == "sync_overhead_claim"

    # Collapsed list_redteam_actions shows final states
    assert len(list_redteam_actions(actions, states=("VERIFIED",))) == 1
    assert len(list_redteam_actions(actions, states=("FALSIFIED",))) == 1
    assert list_redteam_actions(actions, states=("OPEN", "IN_PROGRESS")) == []


def test_structural_pivot_triggers_gate_defer_and_overdue_suppresses_underutil(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    t0 = 1_765_000_000.0
    quiet_state = {"last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0}, "last_audited_failed_gates": 5}

    # 1. REDTEAM_ACTION_OVERDUE fires at priority 1 and suppresses LEARNING_VELOCITY_STALL (Point 8)
    snap_overdue = _make_snap(
        now_ts=t0,
        active_subagents=1,
        terminated_cpu_vms=[f"v{i}" for i in range(7)],
        unclaimed_idle_vms=[f"v{i}" for i in range(7)],
        spend_since_last_confirmed_usd=6.0,
        confirmed_improvements=0,
        open_overdue_p0_actions=[{"action_id": "rt_p0_1", "priority": "P0", "state": "OPEN", "due_ts": t0 - 60}],
    )
    trigs_ov = evaluate_triggers(snap_overdue, quiet_state, cfg)
    assert [t["kind"] for t in trigs_ov] == ["REDTEAM_ACTION_OVERDUE"]

    # 2. CHAINED_ANCHOR_STALL, MICRO_STEP_DEADLOCK, EVAL_OVERHEAD_HIGH, GPU_DUTY_LOW all fire cleanly
    snap_pivots = _make_snap(
        now_ts=t0,
        active_compute_sec_since_promo=7 * 3600.0,
        recent_zero_promo_streak=6,
        consecutive_frozen_ref_fails=3,
        consecutive_micro_step_fails=4,
        median_val_kl=0.015,
        mean_eval_waste_frac=0.38,
        recent_eval_waste_samples=4,
        gpu_duty_pct=0.20,
        active_duty_polls=15,
        running_gates=[{"candidate_id": "g1", "state": "running_virgin", "updated_ts": t0 - 600.0}],
    )
    trigs_piv = evaluate_triggers(snap_pivots, quiet_state, cfg)
    kinds = [t["kind"] for t in trigs_piv]
    assert kinds == ["CHAINED_ANCHOR_STALL", "MICRO_STEP_DEADLOCK", "EVAL_OVERHEAD_HIGH"]
    # Running gate < 45m -> defers tmux inject, BUT run_once opens actions immediately!
    assert all(t["defer_tmux"] is True for t in trigs_piv)

    injected = []
    cfg.state_path.write_text(json.dumps(quiet_state), encoding="utf-8")
    r_def = run_once(
        cfg,
        snapshot_fn=lambda _: snap_pivots,
        inject_fn=lambda s, m: injected.append(m),
        peer_critique_fn=lambda s, tr, c: {},
    )
    assert r_def["deferred_tmux"] is True
    assert r_def["injected"] is False
    assert injected == []
    assert len(list_redteam_actions(cfg.actions_path, states=("OPEN",))) == 3

    # After >45m with running_gates STILL > 0, both structural pivots AND PLATEAU_BREAKER break through!
    snap_after_45m = _make_snap(
        now_ts=t0 + 46 * 60.0,
        pane_tail="different pane after 46m",
        failed_virgin_gates=8,
        recent_zero_promo_streak=6,
        minutes_since_last_promotion=180.0,
        consecutive_frozen_ref_fails=3,
        running_gates=[{"candidate_id": "g1", "state": "running_virgin", "updated_ts": t0}],
    )
    trigs_break = evaluate_triggers(
        snap_after_45m,
        {"last_fired": {"COUNCIL_BACKSTOP": t0}, "last_audited_failed_gates": 2, "gate_defer_since_ts": t0},
        cfg,
    )
    break_kinds = [t["kind"] for t in trigs_break]
    assert "CHAINED_ANCHOR_STALL" in break_kinds
    assert "PLATEAU_BREAKER" in break_kinds
    assert not any(t.get("defer_tmux") for t in trigs_break)

    # Point 8 retired GPU_DUTY_LOW busywork trigger -> idle L4 alone does not fire GPU_DUTY_LOW
    snap_l4 = _make_snap(
        now_ts=t0,
        running_cpu_vms=["c1", "c2", "c3", "c4"],
        gpu_duty_pct=0.80,
        l4_duty_pct=0.0,
        active_duty_polls=18,
    )
    trigs_l4 = evaluate_triggers(snap_l4, quiet_state, cfg)
    assert trigs_l4 == []


def test_codex_stdin_bundle_claude_no_plan_mode_and_3lens_auto_open(tmp_path: Path, monkeypatch):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "runs" / "lab_velocity_ledger.jsonl",
        claims_dir=tmp_path / "runs" / "claims",
        queue_path=tmp_path / "runs" / "candidates.jsonl",
        state_path=tmp_path / "runs" / "s.json",
        decisions_path=tmp_path / "runs" / "d.jsonl",
    )
    snap = _make_snap(
        now_ts=1_765_000_000.0,
        median_val_kl=0.011,
        mean_eval_waste_frac=0.42,
        recent_eval_waste_samples=5,
        consecutive_frozen_ref_fails=3,
    )
    triggers = [{"kind": "CHAINED_ANCHOR_STALL", "priority": 2, "reason": "3 frozen_ref fails"}]

    calls = []

    def fake_run(cmd, **kw):
        calls.append((list(cmd), kw))
        if cmd[0] == "codex":
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "- [SYSTEMS] (P1): eval_waste_frac=0.42 in scripts/fc_eval_fleet.py:120 -> keep warm pool running\n"
                    "- [PARADIGM] (P0): median_val_kl=0.011 in scripts/fc_real_bnw_rl.py:218 -> switch anchor_mode=moving\n"
                    "- [GAMEPLAY] (P1): 0 Space wins -> run Stage E backwards curriculum\n"
                ),
                stderr="",
            )
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "- [SYSTEMS] (P1): L4 GPU idle -> run eval inference on civ5-rl-gpu-v2\n"
                "- [PARADIGM] (P0): frozen_ref stalled 3x -> enable online PPO with moving anchor\n"
                "- [GAMEPLAY] (P1): Deity T80 losses -> focus Stage O opening search\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(harness.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("codex", "claude") else None)
    monkeypatch.setattr(harness.subprocess, "run", fake_run)

    out = run_external_peer_critique(snap, triggers, cfg)
    assert set(out.keys()) == {"codex", "claude"}
    assert len(calls) == 2

    codex_cmd, codex_kw = calls[0]
    assert codex_cmd == ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-"]
    assert codex_kw["timeout"] == 180
    assert "3-Lens Red-Team Council Evidence Bundle" in codex_kw["input"]
    assert "[SYSTEMS]" in codex_kw["input"] and "[PARADIGM]" in codex_kw["input"] and "[GAMEPLAY]" in codex_kw["input"]

    claude_cmd, claude_kw = calls[1]
    assert claude_cmd[:5] == ["claude", "--print", "--allowedTools", "Read,Glob,Grep", "--"]
    assert "--permission-mode" not in claude_cmd
    assert "plan" not in claude_cmd[:5]
    assert claude_kw["timeout"] == 180
    assert "3-Lens Red-Team Council Evidence Bundle" in claude_cmd[5]
    assert "council_context" in claude_cmd[5]

    # Verify bundle file persisted on disk & 6 unique 3-lens findings auto-opened into redteam_actions.jsonl
    bundles = list((tmp_path / "runs" / "council_context").glob("*_bundle.md"))
    assert len(bundles) == 1
    opened = list_redteam_actions(cfg.actions_path, states=("OPEN",))
    assert len(opened) == 6
    assert {a["category"] for a in opened} == {"SYSTEMS", "PARADIGM", "GAMEPLAY"}


def test_hard_20_floor_force_stops_claimed_vms_writes_halt_lock_and_blocks_claims(tmp_path: Path):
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

    # Claim a VM first while budget is healthy
    assert claim_resource(cfg.claims_dir, "civ5-rl-big-e1", "track2", now_ts=t0) is True

    # Pacing warning at $50 remaining ($205 spend -> $45 remaining)
    snap_warn = _make_snap(
        now_ts=t0,
        total_spend_usd=205.0,
        running_cpu_vms=["civ5-rl-big-e1"],
        running_gpu_vms=[],
        active_claims={"civ5-rl-big-e1": {"owner": "track2"}},
        pane_tail="p1",
    )
    r_warn = run_once(cfg, snapshot_fn=lambda _: snap_warn, inject_fn=lambda s, m: None, peer_critique_fn=lambda s, tr, c: {})
    assert r_warn["budget_warnings"] == [50.0]
    assert cfg.budget_state_path.exists()
    bstate = json.loads(cfg.budget_state_path.read_text(encoding="utf-8"))
    assert bstate["effective_spend_usd"] == pytest.approx(205.0)
    assert not cfg.budget_halt_lock_path.exists()

    # Additive unlogged burn pushes effective spend past $230 (remaining <= $20):
    # ledger=228.5 + 2 CPU ($1.04) + 1 GPU ($0.85) + fixed infra ($0.29) over 1h = $230.68 -> remaining $19.32 <= $20!
    cfg.state_path.write_text(
        json.dumps({"last_poll_ts": t0, "last_ledger_spend_usd": 228.5, "unlogged_burn_since_ledger_update": 0.0}),
        encoding="utf-8",
    )
    snap_halt = _make_snap(
        now_ts=t0 + 3600.0,
        total_spend_usd=228.5,
        running_cpu_vms=["civ5-rl-big-e1", "civ5-rl-big-e2", "civ5-controller"],
        running_gpu_vms=["civ5-rl-learner"],
        active_claims={"civ5-rl-big-e1": {"owner": "track2"}, "civ5-rl-learner": {"owner": "track1"}},
        pane_tail="p2",
    )
    force_stopped = []
    r_halt = run_once(
        cfg,
        snapshot_fn=lambda _: snap_halt,
        stop_vm_fn=lambda c, vm: (force_stopped.append(vm) or True),
        peer_critique_fn=lambda s, tr, c: {},
    )
    assert r_halt["budget_blocked"] is True
    # ALL running civ5-rl-* VMs (INCLUDING claimed civ5-rl-big-e1 and civ5-rl-learner!) are force-stopped; controller untouched
    assert sorted(force_stopped) == ["civ5-rl-big-e1", "civ5-rl-big-e2", "civ5-rl-learner"]
    assert cfg.budget_halt_lock_path.exists()

    # BUDGET_HALT.lock now causes claim_resource to immediately return None (unless ignore_budget_halt=True)
    assert claim_resource(cfg.claims_dir, "civ5-rl-big-e9", "track3", now_ts=t0 + 3610.0) is None
    assert claim_resource(cfg.claims_dir, "civ5-rl-big-e9", "track3", now_ts=t0 + 3610.0, ignore_budget_halt=True) is True


def test_run_6h_self_profile_and_zero_torch_imports(tmp_path: Path):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    t0 = 1_765_000_000.0
    open_redteam_action(
        cfg.actions_path,
        source="codex",
        priority="P0",
        category="PARADIGM",
        finding="Move off frozen_ref anchor",
        now_ts=t0 - 7200.0,
    )
    snap = _make_snap(
        now_ts=t0,
        total_virgin_gates=10,
        failed_virgin_gates=8,
        cpu_duty_pct=0.72,
        gpu_duty_pct=0.25,
        l4_duty_pct=0.0,
        active_duty_polls=20,
        git_behind_count=3,
        chained_anchor_advances_24h=1,
    )
    state = {"last_self_profile_ts": 0.0}
    out_path = run_6h_self_profile(snap, state, cfg, force=False)
    assert out_path == cfg.self_profile_path
    assert out_path is not None and out_path.exists()
    md = out_path.read_text(encoding="utf-8")
    assert "Lab 6-Hour Self-Profile" in md
    assert "CPU duty: `72.0%`" in md
    assert "GPU duty: `25.0%`" in md
    assert "Git behind count (`HEAD..origin/main`): `3`" in md
    assert "Reconciliation gap: `+10`" in md
    assert "P0 overdue=1" in md
    assert "Move off frozen_ref anchor" in md
    # Within 6h interval, non-forced call returns None
    assert run_6h_self_profile(snap, state, cfg, force=False) is None

    # Zero-PyTorch guarantee: all 3 scripts import cleanly when torch is blocked
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    check_code = (
        f"import sys; sys.modules['torch'] = None; sys.path.insert(0, {scripts_dir!r}); "
        "import fc_taste, fc_lab_coord, fc_controller_harness; "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None"
    )
    res = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_prune_stale_online_rl_shards_preserves_checkpoints_and_fresh_shards(tmp_path: Path):
    from fc_controller_harness import prune_stale_online_rl_shards

    runs_dir = tmp_path / "runs"
    lin = runs_dir / "online_rl" / "s18_test" / "iter_001"
    lin.mkdir(parents=True)
    old_fct1 = lin / "g1.fct1"
    old_npz = lin / "batch.npz"
    fresh_npz = lin / "fresh.npz"
    ckpt = lin / "pi_1.cvfc"
    manifest = lin / "manifest.json"

    fdir = runs_dir / "fast_screens" / "fs01"
    fdir.mkdir(parents=True)
    fs_old_npz = fdir / "old_rollout.npz"
    fs_recent_npz = fdir / "recent_rollout.npz"
    fs_json = fdir / "summary.json"
    fs_md = fdir / "notes.md"
    fs_manifest = fdir / "manifest.json"
    fs_ckpt = fdir / "best.cvfc"

    for fp in (
        old_fct1,
        old_npz,
        fresh_npz,
        ckpt,
        manifest,
        fs_old_npz,
        fs_recent_npz,
        fs_json,
        fs_md,
        fs_manifest,
        fs_ckpt,
    ):
        fp.write_bytes(b"x" * 1024)

    now = 1_765_000_000.0
    # 1000s > 900s (15 min default) for online_rl
    os.utime(old_fct1, (now - 1000, now - 1000))
    os.utime(old_npz, (now - 1000, now - 1000))
    os.utime(ckpt, (now - 200_000, now - 200_000))
    os.utime(manifest, (now - 200_000, now - 200_000))
    os.utime(fresh_npz, (now - 300, now - 300))

    # fast_screens: >48h (172800s) vs <48h
    os.utime(fs_old_npz, (now - 180_000, now - 180_000))
    os.utime(fs_recent_npz, (now - 3600, now - 3600))
    os.utime(fs_json, (now - 200_000, now - 200_000))
    os.utime(fs_md, (now - 200_000, now - 200_000))
    os.utime(fs_manifest, (now - 200_000, now - 200_000))
    os.utime(fs_ckpt, (now - 200_000, now - 200_000))

    # Above default 60GB threshold -> does nothing
    r_ok = prune_stale_online_rl_shards(runs_dir, now_ts=now, free_gb_override=65.0)
    assert r_ok["pruned_files"] == 0
    assert old_fct1.exists() and old_npz.exists() and fs_old_npz.exists()

    # Below default 60GB threshold (e.g. 55GB) -> prunes online_rl >15m shards + fast_screens >48h .npz only!
    r_low = prune_stale_online_rl_shards(runs_dir, now_ts=now, free_gb_override=55.0)
    assert r_low["pruned_files"] == 3
    assert not old_fct1.exists() and not old_npz.exists() and not fs_old_npz.exists()
    assert fresh_npz.exists() and ckpt.exists() and manifest.exists()
    assert fs_recent_npz.exists() and fs_json.exists() and fs_md.exists() and fs_manifest.exists() and fs_ckpt.exists()


def test_monotonic_sku_budget_tracking_and_dead_tmux_burn(tmp_path: Path, monkeypatch):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )

    # 1. SKU hourly rate helper checks
    assert harness.vm_hourly_rate_usd("civ5-rl-learner", "a2-highgpu-1g") == pytest.approx(1.10)
    assert harness.vm_hourly_rate_usd("civ5-rl-a100-burst-1", "") == pytest.approx(1.10)
    assert harness.vm_hourly_rate_usd("civ5-rl-gpu-v2", "g2-standard-16") == pytest.approx(0.45)
    assert harness.vm_hourly_rate_usd("civ5-rl-l4-burst-1", "g2-standard-12") == pytest.approx(0.45)
    assert harness.vm_hourly_rate_usd("civ5-rl-l4-burst-2", "g2-standard-8") == pytest.approx(0.45)
    assert harness.vm_hourly_rate_usd("civ5-rl-l4-burst-3", "") == pytest.approx(0.45)
    assert harness.vm_hourly_rate_usd("civ5-rl-train-1", "n2d-highcpu-128") == pytest.approx(0.58)
    assert harness.vm_hourly_rate_usd("fc-rl-spot-e5b", "n2-highcpu-96") == pytest.approx(0.44)
    assert harness.vm_hourly_rate_usd("civ5-rl-generic-cpu", "") == pytest.approx(0.52)
    assert harness.vm_hourly_rate_usd("civ5-rl-generic-gpu", "") == pytest.approx(0.85)

    # 2. L4 Spot ($0.45/hr) vs A100 Spot ($1.10/hr) + fixed infra ($0.29/hr)
    t0 = 1_765_000_000.0
    state = {"last_poll_ts": t0, "last_ledger_spend_usd": 50.0, "unlogged_burn_since_ledger_update": 0.0}

    snap_l4 = _make_snap(
        now_ts=t0 + 3600.0,
        total_spend_usd=50.0,
        running_cpu_vms=[],
        running_gpu_vms=["civ5-rl-l4-burst-1"],
        vm_machine_types={"civ5-rl-l4-burst-1": "g2-standard-16"},
    )
    harness.accumulate_live_burn(snap_l4, state, cfg)
    state["last_poll_ts"] = snap_l4.now_ts
    eff1 = harness.compute_effective_spend(snap_l4.total_spend_usd, state)
    assert eff1 == pytest.approx(50.0 + 0.45 + 0.29, abs=1e-5)

    snap_a100 = _make_snap(
        now_ts=t0 + 7200.0,
        total_spend_usd=50.0,
        running_cpu_vms=[],
        running_gpu_vms=["civ5-rl-learner"],
        vm_machine_types={"civ5-rl-learner": "a2-highgpu-1g"},
    )
    harness.accumulate_live_burn(snap_a100, state, cfg)
    state["last_poll_ts"] = snap_a100.now_ts
    eff2 = harness.compute_effective_spend(snap_a100.total_spend_usd, state)
    assert eff2 == pytest.approx(eff1 + 1.10 + 0.29, abs=1e-5)  # 52.13

    # 3. Adding a tiny $0.10 ledger row MUST NEVER drop effective_spend_usd backwards!
    snap_tiny_ledger = _make_snap(
        now_ts=t0 + 7200.0,
        total_spend_usd=50.10,
        running_cpu_vms=[],
        running_gpu_vms=[],
    )
    harness.accumulate_live_burn(snap_tiny_ledger, state, cfg)
    eff3 = harness.compute_effective_spend(snap_tiny_ledger.total_spend_usd, state)
    assert eff3 >= eff2
    assert eff3 == pytest.approx(eff2, abs=1e-5)
    assert state["unlogged_burn_since_ledger_update"] == pytest.approx(2.13 - 0.10, abs=1e-5)

    # Another $0.10 ledger row + 1h of fixed infra ($0.29/hr) strictly advances effective spend by $0.29
    snap_fixed_plus_ledger = _make_snap(
        now_ts=t0 + 10_800.0,
        total_spend_usd=50.20,
        running_cpu_vms=[],
        running_gpu_vms=[],
    )
    harness.accumulate_live_burn(snap_fixed_plus_ledger, state, cfg)
    eff4 = harness.compute_effective_spend(snap_fixed_plus_ledger.total_spend_usd, state)
    assert eff4 == pytest.approx(eff3 + 0.29, abs=1e-5)

    # 4. Dead-tmux path accrues live/fixed burn before early return
    cfg.ledger_path.write_text(
        json.dumps({"wave_id": "virgin_gate_w1", "record_type": "virgin_gate", "compute_usd": 10.0, "timestamp_unix": t0}) + "\n",
        encoding="utf-8",
    )
    cfg.state_path.write_text(
        json.dumps({
            "last_poll_ts": t0,
            "last_ledger_spend_usd": 10.0,
            "unlogged_burn_since_ledger_update": 0.0,
            "estimated_live_burn_usd": 0.0,
            "last_fired": {"AUTO_REVIVE": t0 + 3500.0},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(harness.time, "time", lambda: t0 + 3600.0)
    r_dead = run_once(
        cfg,
        session_alive_fn=lambda _: False,
        cleanup_orphans_fn=lambda _: ["civ5-rl-l4-burst-1"],
        revive_fn=lambda _: False,
    )
    assert r_dead["session_missing"] is True
    assert r_dead["snapshot"]["effective_spend_usd"] == pytest.approx(10.0 + 0.45 + 0.29, abs=1e-4)
    saved_st = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert saved_st["last_poll_ts"] == pytest.approx(t0 + 3600.0)
    saved_budget = json.loads(cfg.budget_state_path.read_text(encoding="utf-8"))
    assert saved_budget["effective_spend_usd"] == pytest.approx(10.0 + 0.45 + 0.29, abs=1e-4)


def test_disposable_burst_vm_auto_delete_and_fc_rl_spot_coverage(tmp_path: Path, monkeypatch):
    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "candidates.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )

    # Prefix & disposable classification checks
    assert harness._is_managed_worker_vm("civ5-rl-exp2") is True
    assert harness._is_managed_worker_vm("civ5-rl-l4-burst-1") is True
    assert harness._is_managed_worker_vm("fc-rl-spot-e5a") is True
    assert harness._is_managed_worker_vm("civ5-controller") is False
    assert harness._is_managed_worker_vm("prod-web-1") is False

    assert harness._is_disposable_burst_vm("civ5-rl-l4-burst-1") is True
    assert harness._is_disposable_burst_vm("civ5-rl-a100-burst-2") is True
    assert harness._is_disposable_burst_vm("fc-rl-spot-e5a") is True
    assert harness._is_disposable_burst_vm("civ5-rl-exp2") is False
    assert harness._is_disposable_burst_vm("civ5-rl-big-c1") is False
    assert harness._is_disposable_burst_vm("civ5-controller") is False
    assert harness._is_disposable_burst_vm("prod-burst-db") is False

    # Verify gcloud commands issued by reap_live_orphan_vms (delete for burst + terminated burst sweep; stop for persistent)
    gcloud_calls = []

    def fake_subproc_run(cmd, **kw):
        gcloud_calls.append(list(cmd))
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return SimpleNamespace(returncode=0, stdout="TERMINATED\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(harness.subprocess, "run", fake_subproc_run)
    monkeypatch.setattr(harness, "_lookup_vm_zone", lambda c, n: "us-central1-a")

    t0 = 1_765_000_000.0
    state = {
        "unclaimed_running_since": {
            "civ5-rl-exp2": t0,
            "civ5-rl-l4-burst-1": t0,
            "fc-rl-spot-e5a": t0,
        },
        "unclaimed_running_polls": {
            "civ5-rl-exp2": 1,
            "civ5-rl-l4-burst-1": 1,
            "fc-rl-spot-e5a": 1,
        },
    }
    snap = _make_snap(
        now_ts=t0 + 600.0,
        running_cpu_vms=["civ5-rl-exp2", "fc-rl-spot-e5a"],
        running_gpu_vms=["civ5-rl-l4-burst-1"],
        terminated_cpu_vms=["civ5-rl-big-c1", "fc-rl-spot-w2a"],
        terminated_gpu_vms=["civ5-rl-a100-burst-2", "civ5-rl-l4-burst-claimed"],
        active_claims={"civ5-rl-l4-burst-claimed": {"owner": "track1"}},
    )
    reaped = harness.reap_live_orphan_vms(snap, state, cfg)
    assert sorted(reaped) == [
        "civ5-rl-a100-burst-2",
        "civ5-rl-exp2",
        "civ5-rl-l4-burst-1",
        "fc-rl-spot-e5a",
        "fc-rl-spot-w2a",
    ]

    deleted_vms = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "delete"]]
    stopped_vms = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "stop"]]
    assert sorted(deleted_vms) == [
        "civ5-rl-a100-burst-2",
        "civ5-rl-l4-burst-1",
        "fc-rl-spot-e5a",
        "fc-rl-spot-w2a",
    ]
    assert stopped_vms == ["civ5-rl-exp2"]
    assert "civ5-rl-big-c1" not in deleted_vms and "civ5-rl-big-c1" not in stopped_vms
    assert "civ5-rl-l4-burst-claimed" not in deleted_vms

    # Verify stop_unclaimed_running_workers deletes RUNNING + TERMINATED burst/fc-rl-spot VMs and stops RUNNING persistent VMs
    gcloud_calls.clear()
    list_payload = json.dumps([
        {"name": "civ5-controller", "zone": "projects/p/zones/us-central1-a", "status": "RUNNING"},
        {"name": "civ5-rl-exp2", "zone": "projects/p/zones/us-east1-b", "status": "RUNNING"},
        {"name": "civ5-rl-big-c1", "zone": "projects/p/zones/us-central1-c", "status": "TERMINATED"},
        {"name": "civ5-rl-l4-burst-9", "zone": "projects/p/zones/us-central1-a", "status": "RUNNING"},
        {"name": "civ5-rl-a100-burst-9", "zone": "projects/p/zones/us-central1-a", "status": "TERMINATED"},
        {"name": "fc-rl-spot-e5a", "zone": "projects/p/zones/us-east5-a", "status": "TERMINATED"},
    ])
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (
        "TERMINATED\n" if cmd[:4] == ["gcloud", "compute", "instances", "describe"] else list_payload
    ))
    cleaned = stop_unclaimed_running_workers(cfg)
    assert sorted(cleaned) == ["civ5-rl-a100-burst-9", "civ5-rl-exp2", "civ5-rl-l4-burst-9", "fc-rl-spot-e5a"]
    del2 = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "delete"]]
    stop2 = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "stop"]]
    assert sorted(del2) == ["civ5-rl-a100-burst-9", "civ5-rl-l4-burst-9", "fc-rl-spot-e5a"]
    assert stop2 == ["civ5-rl-exp2"]

    # Verify force_stop_all_running_workers also deletes burst VMs (running or unclaimed TERMINATED) and stops persistent VMs
    gcloud_calls.clear()
    force_snap = _make_snap(
        now_ts=t0 + 900.0,
        running_cpu_vms=["civ5-rl-exp2"],
        running_gpu_vms=["civ5-rl-l4-burst-3"],
        terminated_cpu_vms=["fc-rl-spot-w2b", "civ5-rl-big-c1"],
        terminated_gpu_vms=["civ5-rl-a100-burst-3"],
        active_claims={"civ5-rl-l4-burst-3": {"owner": "track1"}},
    )
    forced = harness.force_stop_all_running_workers(force_snap, cfg)
    assert sorted(forced) == ["civ5-rl-a100-burst-3", "civ5-rl-exp2", "civ5-rl-l4-burst-3", "fc-rl-spot-w2b"]
    del3 = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "delete"]]
    stop3 = [cmd[4] for cmd in gcloud_calls if cmd[:4] == ["gcloud", "compute", "instances", "stop"]]
    assert sorted(del3) == ["civ5-rl-a100-burst-3", "civ5-rl-l4-burst-3", "fc-rl-spot-w2b"]
    assert stop3 == ["civ5-rl-exp2"]


def test_parse_ledger_backfills_val_kl_and_family_from_queue_and_outcomes(tmp_path: Path):
    now = 1_796_770_000.0
    ledger = tmp_path / "ledger.jsonl"
    queue = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "taste_outcomes.jsonl"

    ledger.write_text(
        "\n".join([
            json.dumps({
                "ts": now - 3600,
                "record_type": "virgin_gate",
                "wave_id": "virgin_s16a_v3_v25_912201",
                "candidate": "s16a_v3_exact_v25_virgin",
                "seed_panel": "912201..912236",
                "promoted": False,
                "net_wins": -1,
                "wall_s": 268.2,
                "eval_waste_frac": 0.2172,
                "est_usd": 0.18,
            }),
            json.dumps({
                "ts": now - 1800,
                "record_type": "virgin_gate",
                "wave_id": "virgin_s16m_v3_v25_912301",
                "candidate": "s16m_v3_ties70_exact_v25_virgin",
                "seed_panel": "912301..912336",
                "promoted": False,
                "net_wins": 1,
                "wall_s": 820.2,
                "eval_waste_frac": 0.1325,
                "est_usd": 0.53,
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    queue.write_text(
        "\n".join([
            json.dumps({
                "candidate_id": "s16a_v3_exact_v25_virgin",
                "seed_panel": "virgin_v25_912201_912236",
                "paradigm_family": "offline_moving_anchor",
                "anchor_mode": "frozen_ref",
                "val_mean_sub_kl": 0.023303,
            }),
            json.dumps({
                "candidate_id": "s16m_v3_ties70_exact_v25_virgin",
                "seed_panel": "virgin_v25_912301_912336",
                "paradigm_family": "weight_merge_soup",
                "anchor_mode": "frozen_ref",
                "val_mean_sub_kl": None,
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    outcomes.write_text("", encoding="utf-8")

    out = parse_ledger(ledger, now_ts=now, queue_path=queue, outcomes_path=outcomes)
    assert out["median_val_kl"] == 0.0233
    assert out["consecutive_frozen_ref_fails"] == 2
    assert out["chained_anchor_advances_24h"] == 0
    assert out["recent_virgin_gates"][0]["paradigm_family"] in ("offline_moving_anchor", "offline_smdp_vgs")
    assert out["recent_virgin_gates"][0]["val_mean_sub_kl"] == 0.023303
    assert out["recent_virgin_gates"][1]["paradigm_family"] in ("weight_merge_soup", "model_merge")
    assert out["recent_virgin_gates"][1]["anchor_mode"] == "frozen_ref"
