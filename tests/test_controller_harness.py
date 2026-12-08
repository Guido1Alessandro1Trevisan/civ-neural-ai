import json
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


def _make_snap(**overrides) -> LabSnapshot:
    base = dict(
        now_ts=1_765_000_000.0,
        total_waves=4,
        recent_zero_promo_streak=0,
        minutes_since_last_promotion=15.0,
        screens_per_hr=8.0,
        virgin_evals_per_hr=1.5,
        total_spend_usd=10.0,
        running_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6"],
        terminated_cpu_vms=["v7", "v8"],
        running_gpu_vms=["civ5-rl-learner"],
        active_subagents=3,
        active_tasks=2,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
    )
    base.update(overrides)
    return LabSnapshot(**base)


def test_parse_ledger_tracks_screens_per_hr_and_zero_promo_streak(tmp_path: Path):
    now = 1_765_000_000.0
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {"wave_id": "w1", "timestamp_unix": now - 7000, "compute_usd": 1.0, "confirmed_improvement": True},
        {"wave_id": "w2", "timestamp_unix": now - 5400, "compute_usd": 1.5, "confirmed_improvement": False},
        {"wave_id": "w3", "timestamp_unix": now - 1800, "compute_usd": 2.0, "confirmed_improvement": False},
        {"wave_id": "s01_a", "record_type": "fast_screen", "timestamp_unix": now - 1200, "compute_usd": 0.1},
        {"wave_id": "s01_b", "record_type": "fast_screen", "timestamp_unix": now - 600, "compute_usd": 0.1},
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = parse_ledger(ledger, now_ts=now)
    assert out["total_waves"] == 3
    assert out["recent_zero_promo_streak"] == 2
    assert out["minutes_since_last_promotion"] > 110.0
    assert out["screens_per_hr"] >= 1.0
    assert abs(out["total_spend_usd"] - 4.7) < 1e-6


def test_plateau_breaker_triggers_council_and_respects_budget_floor():
    cfg = HarnessConfig()
    snap = _make_snap(recent_zero_promo_streak=3, minutes_since_last_promotion=120.0)
    trigs = evaluate_triggers(snap, {"last_fired": {}}, cfg)
    kinds = [t["kind"] for t in trigs]
    assert "PLATEAU_BREAKER" in kinds
    assert "COUNCIL_CHECKPOINT" not in kinds  # Plateau breaker subsumes scheduled council
    msg = format_intervention_message(trigs, snap, cfg)
    assert "4 READ-ONLY ADVERSARIAL & SCOUT SUBAGENTS" in msg

    # Hard budget reserve floor ($20 remaining) disables all spend triggers
    broke_snap = _make_snap(recent_zero_promo_streak=4, minutes_since_last_promotion=200.0, total_spend_usd=131.0)
    assert evaluate_triggers(broke_snap, {"last_fired": {}}, cfg) == []


def test_underutilization_velocity_and_idle_nudge_with_cooldown(tmp_path: Path):
    cfg = HarnessConfig(
        ledger_path=tmp_path / "l.jsonl",
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    now = 1_765_000_000.0
    injected_msgs = []

    snap_idle = _make_snap(
        now_ts=now,
        screens_per_hr=1.0,
        active_subagents=0,
        active_tasks=0,
        controller_idle_at_prompt=True,
        running_cpu_vms=[],
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"],
    )
    # First poll records idle_since_ts and fires council + underutilization + velocity
    r1 = run_once(
        cfg,
        snapshot_fn=lambda _: snap_idle,
        inject_fn=lambda s, m: injected_msgs.append((s, m)),
        peer_critique_fn=lambda snap, trigs, c: {"codex": "/tmp/mock_codex.md"},
    )
    assert r1["injected"] is True
    assert any(t["kind"] == "UNDERUTILIZATION" for t in r1["triggers"])
    assert any(t["kind"] == "VELOCITY_ALARM" for t in r1["triggers"])
    assert "codex=/tmp/mock_codex.md" in r1["message"]

    # 6 minutes later, still idle -> IDLE_NUDGE fires while underutilization/velocity stay on cooldown
    snap_idle2 = _make_snap(
        now_ts=now + 360.0,
        screens_per_hr=1.0,
        active_subagents=0,
        active_tasks=0,
        controller_idle_at_prompt=True,
        running_cpu_vms=[],
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"],
    )
    r2 = run_once(cfg, snapshot_fn=lambda _: snap_idle2, inject_fn=lambda s, m: injected_msgs.append((s, m)))
    assert [t["kind"] for t in r2["triggers"]] == ["IDLE_NUDGE"]
    assert len(injected_msgs) == 2

    # Queued message suppresses injection (never double-queues)
    snap_queued = _make_snap(now_ts=now + 6000.0, has_queued_messages=True, screens_per_hr=0.5)
    r3 = run_once(cfg, snapshot_fn=lambda _: snap_queued, inject_fn=lambda s, m: injected_msgs.append((s, m)))
    assert r3["injected"] is False
    assert r3["skipped_queued"] is True

    # Background shell tasks must NOT mask low active_subagents while Spot VMs sit idle
    snap_masked = _make_snap(
        now_ts=now + 4000.0,
        active_subagents=2,
        active_tasks=4,
        terminated_cpu_vms=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
    )
    trigs_masked = evaluate_triggers(snap_masked, {"last_fired": {"COUNCIL_CHECKPOINT": now + 3900.0}}, cfg)
    assert any(t["kind"] == "UNDERUTILIZATION" for t in trigs_masked)


def test_parse_tmux_status():
    active_pane = "esc to cancel   Gemini 4 Neon · high · 3 subagent(s) · 2 task(s) · /tasks"
    p = parse_tmux_status(active_pane)
    assert p["active_subagents"] == 3
    assert p["active_tasks"] == 2
    assert p["controller_idle_at_prompt"] is False

    idle_pane = ">\n──────────────────────────────────────────\nGemini 4 Neon · high"
    p2 = parse_tmux_status(idle_pane)
    assert p2["controller_idle_at_prompt"] is True
