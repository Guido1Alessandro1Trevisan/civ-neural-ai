import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fc_controller_harness import (
    HarnessConfig,
    LabSnapshot,
    evaluate_triggers,
    format_intervention_message,
    parse_ledger,
    parse_tmux_status,
    run_once,
)
from fc_lab_coord import (
    claim_resource,
    enqueue_candidate,
    list_active_claims,
    release_claim,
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
