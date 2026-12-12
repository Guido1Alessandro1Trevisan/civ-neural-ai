"""Unit tests for the simplified Pure Infra Guard (`fc_controller_harness.py`) and Atomic Coord/Board (`fc_lab_coord.py`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_controller_harness as harness  # noqa: E402
import fc_lab_coord as coord  # noqa: E402


def _make_cfg(tmp_path: Path, **overrides) -> harness.HarnessConfig:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    defaults = dict(
        repo_dir=tmp_path,
        ledger_path=runs / "lab_velocity_ledger.jsonl",
        experiments_path=runs / "experiments.jsonl",
        claims_dir=runs / "claims",
        queue_path=runs / "candidates.jsonl",
        state_path=runs / "harness_watchdog_state.json",
        decisions_path=runs / "harness_decisions.jsonl",
        budget_state_path=runs / "budget_state.json",
        budget_halt_lock_path=runs / "BUDGET_HALT.lock",
        handoff_path=runs / "HANDOFF.md",
    )
    defaults.update(overrides)
    return harness.HarnessConfig(**defaults)


def test_atomic_flock_claims_renew_purge_and_budget_halt_refusal(tmp_path: Path, capsys) -> None:
    claims_dir = tmp_path / "runs" / "claims"
    t0 = 1_765_000_000.0
    assert coord.claim_resource(claims_dir, "civ5-rl-train-1", owner="track1", ttl_sec=600.0, pid=os.getpid(), now_ts=t0) is True
    assert coord.claim_resource(claims_dir, "civ5-rl-train-1", owner="track2", ttl_sec=600.0, pid=os.getpid(), now_ts=t0 + 10.0) is False
    assert coord.renew_claim(claims_dir, "civ5-rl-train-1", owner="track2", ttl_sec=1200.0, now_ts=t0 + 20.0) is False
    assert coord.renew_claim(claims_dir, "civ5-rl-train-1", owner="track1", ttl_sec=1200.0, now_ts=t0 + 20.0) is True
    active = coord.list_active_claims(claims_dir, now_ts=t0 + 700.0)
    assert "civ5-rl-train-1" in active

    # Dead-PID & expired claims purged cleanly
    assert coord.claim_resource(claims_dir, "civ5-rl-dead", owner="track3", ttl_sec=600.0, pid=999_999_999, now_ts=t0) is True
    purged = coord.purge_stale_claims(claims_dir, now_ts=t0 + 10.0)
    assert "civ5-rl-dead" in purged
    assert "civ5-rl-train-1" not in purged

    # BUDGET_HALT.lock refuses new claims unless ignore_budget_halt=True
    halt_lock = tmp_path / "runs" / "BUDGET_HALT.lock"
    halt_lock.write_text('{"reason":"test"}\n', encoding="utf-8")
    assert coord.claim_resource(claims_dir, "civ5-rl-train-2", owner="track2", now_ts=t0) is None
    assert coord.claim_resource(claims_dir, "civ5-rl-train-2", owner="track2", ignore_budget_halt=True, now_ts=t0) is True

    # CLI release & purge
    rc = coord.main(["--claims-dir", str(claims_dir), "release", "civ5-rl-train-1", "--owner", "track1"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["released"] is True


def test_experiments_jsonl_and_one_page_board_renderer(tmp_path: Path, capsys) -> None:
    runs = tmp_path / "runs"
    exp_path = runs / "experiments.jsonl"
    board_path = runs / "BOARD.md"
    queue_path = runs / "candidates.jsonl"
    budget_path = runs / "budget_state.json"
    runs.mkdir(parents=True, exist_ok=True)
    budget_path.write_text(json.dumps({
        "total_budget_usd": 750.0, "effective_spend_usd": 120.5, "remaining_budget_usd": 629.5, "budget_halted": False
    }), encoding="utf-8")

    # Log 3 consecutive failed runs + 1 ceiling breach -> Board flags Council Due = YES
    for i in range(1, 4):
        coord.record_experiment(
            exp_path,
            exp_id=f"exp_{i}",
            hypothesis=f"Test hypothesis {i}",
            status="FAILED",
            champion_id="Arm D",
            delta_wins=-1,
            cost_usd=4.5,
            ceiling_breaches=["ENTITY_OVERFLOW_CEILING"] if i == 3 else [],
            now_ts=1_765_000_000.0 + i * 100.0,
            board_path=board_path,
        )
    coord.render_board(exp_path, board_path, queue_path=queue_path, budget_state_path=budget_path)
    md = board_path.read_text(encoding="utf-8")
    assert "# CivRL Experiment Board" in md
    assert "`Arm D`" in md
    assert "`3` consecutive fails" in md
    assert "ENTITY_OVERFLOW_CEILING" in md
    assert "YES (--council)" in md
    assert "`$120.50` / `$750.00`" in md

    # CLI record-exp with PROMOTED resets consecutive fails & updates champion
    rc = coord.main([
        "--experiments-path", str(exp_path),
        "--board-path", str(board_path),
        "record-exp",
        "--id", "v26_varlen_c1",
        "--hypothesis", "Dynamic L=128 entity scaling",
        "--status", "PROMOTED",
        "--delta-wins", "6",
        "--cost-usd", "11.25",
    ])
    assert rc == 0
    _ = capsys.readouterr()
    md2 = board_path.read_text(encoding="utf-8")
    assert "**Champion:** `v26_varlen_c1`" in md2
    assert "`0` consecutive fails" in md2


def test_budget_enforcement_default_1050_20_halt_lock_and_vm_teardown(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.total_budget_usd == 1050.0
    assert cfg.reserve_floor_usd == 20.0

    # Seed logged spend at $1035 -> remaining $15 <= $20 reserve floor -> BUDGET HALT
    cfg.ledger_path.write_text(json.dumps({"compute_usd": 1035.0}) + "\n", encoding="utf-8")
    t0 = 1_765_100_000.0
    coord.claim_resource(cfg.claims_dir, "civ5-rl-train-1", owner="track1", ttl_sec=1800.0, pid=os.getpid(), now_ts=t0)

    vms = [
        {"name": "civ5-controller", "zone": "us-central1-a", "machineType": "e2-standard-4", "status": "RUNNING"},
        {"name": "civ5-rl-train-1", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "fc-rl-spot-burst-1", "zone": "us-central1-b", "machineType": "n2d-highcpu-96", "status": "RUNNING"},
        {"name": "civ5-rl-burst-2", "zone": "us-central1-b", "machineType": "n2d-highcpu-96", "status": "TERMINATED"},
    ]
    stopped, deleted = [], []
    restarts = []

    res = harness.run_once(
        cfg,
        now_ts=t0,
        list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        delete_vm_fn=lambda _c, n, _z: (deleted.append(n) or True),
        alive_fn=lambda _s: False,  # Even when dead, budget halt MUST block restart!
        restart_fn=lambda _c: (restarts.append(True) or True),
        free_gb_override=100.0,
    )
    assert res["budget_halted"] is True
    assert res["restarted"] is False
    assert restarts == []
    assert "civ5-controller" not in stopped and "civ5-controller" not in deleted
    assert stopped == ["civ5-rl-train-1"]
    assert set(deleted) == {"fc-rl-spot-burst-1", "civ5-rl-burst-2"}
    assert cfg.budget_halt_lock_path.is_file()
    assert cfg.budget_state_path.is_file()
    bstate = json.loads(cfg.budget_state_path.read_text(encoding="utf-8"))
    assert bstate["budget_halted"] is True
    assert bstate["reserve_floor_usd"] == 20.0


def test_orphan_vm_reaper_grace_window_and_never_touches_controller_or_claimed(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, orphan_vm_min_polls=2, orphan_vm_grace_min=9.0)
    t0 = 1_765_200_000.0
    coord.claim_resource(cfg.claims_dir, "civ5-rl-claimed", owner="track1", ttl_sec=3600.0, pid=os.getpid(), now_ts=t0)
    vms = [
        {"name": "civ5-controller", "zone": "us-central1-a", "machineType": "e2-standard-4", "status": "RUNNING"},
        {"name": "civ5-rl-claimed", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "civ5-rl-orphan", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "fc-rl-spot-orphan", "zone": "us-central1-b", "machineType": "n2d-highcpu-96", "status": "RUNNING"},
        {"name": "fc-rl-spot-dead", "zone": "us-central1-b", "machineType": "n2d-highcpu-96", "status": "TERMINATED"},
    ]
    stopped, deleted = [], []

    # Poll 1: terminated burst deleted immediately; running orphans wait for grace window
    r1 = harness.run_once(
        cfg, now_ts=t0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        delete_vm_fn=lambda _c, n, _z: (deleted.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == []
    assert deleted == ["fc-rl-spot-dead"]
    assert r1["reaped_vms"] == ["fc-rl-spot-dead"]

    # Poll 2 after 10 min (>9 min grace): persistent orphan stopped, burst orphan deleted; claimed & controller untouched
    vms2 = [v for v in vms if v["name"] != "fc-rl-spot-dead"]
    r2 = harness.run_once(
        cfg, now_ts=t0 + 600.0, list_vms_fn=lambda _c: vms2,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        delete_vm_fn=lambda _c, n, _z: (deleted.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == ["civ5-rl-orphan"]
    assert deleted == ["fc-rl-spot-dead", "fc-rl-spot-orphan"]
    assert set(r2["reaped_vms"]) == {"civ5-rl-orphan", "fc-rl-spot-orphan"}


def test_crash_only_restart_never_interrupts_live_session_and_respects_cooldown(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, auto_revive_cooldown_min=15.0)
    t0 = 1_765_300_000.0
    restarts = []

    # Live session -> ZERO restarts, ZERO interrupts
    r_live = harness.run_once(
        cfg, now_ts=t0, list_vms_fn=lambda _c: [], alive_fn=lambda _s: True,
        restart_fn=lambda _c: (restarts.append("should_not_happen") or True), free_gb_override=100.0,
    )
    assert r_live["controller_alive"] is True and r_live["restarted"] is False and restarts == []

    # Dead session -> restarts once
    r_dead1 = harness.run_once(
        cfg, now_ts=t0 + 60.0, list_vms_fn=lambda _c: [], alive_fn=lambda _s: False,
        restart_fn=lambda _c: (restarts.append("revived_1") or True), free_gb_override=100.0,
    )
    assert r_dead1["restarted"] is True and restarts == ["revived_1"]

    # Still dead 5 min later -> blocked by 15 min cooldown
    r_dead2 = harness.run_once(
        cfg, now_ts=t0 + 360.0, list_vms_fn=lambda _c: [], alive_fn=lambda _s: False,
        restart_fn=lambda _c: (restarts.append("revived_2") or True), free_gb_override=100.0,
    )
    assert r_dead2["restarted"] is False and len(restarts) == 1

    # Dead 20 min later -> cooldown elapsed, restarts again
    r_dead3 = harness.run_once(
        cfg, now_ts=t0 + 1200.0, list_vms_fn=lambda _c: [], alive_fn=lambda _s: False,
        restart_fn=lambda _c: (restarts.append("revived_3") or True), free_gb_override=100.0,
    )
    assert r_dead3["restarted"] is True and len(restarts) == 2


def test_is_controller_process_alive_checks_pane_state_never_spinner(monkeypatch: pytest.MonkeyPatch) -> None:
    # Alive agy process
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (0, "0 agy\n", "") if "list-panes" in cmd else (0, "", ""))
    assert harness.is_controller_process_alive("civ") is True

    # Exited to bare bash shell -> dead
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (0, "0 bash\n", "") if "list-panes" in cmd else (0, "", ""))
    assert harness.is_controller_process_alive("civ") is False

    # Dead pane -> dead
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (0, "1 agy\n", "") if "list-panes" in cmd else (0, "", ""))
    assert harness.is_controller_process_alive("civ") is False


def test_prune_stale_online_rl_shards_preserves_checkpoints_and_fresh_shards(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    it_dir = runs / "online_rl" / "lin1" / "iter_0001"
    it_dir.mkdir(parents=True)
    now = 1_765_400_000.0

    old_fct = it_dir / "old.fct1"
    old_npz = it_dir / "old.npz"
    fresh_npz = it_dir / "fresh.npz"
    ckpt = it_dir / "policy.cvfc"
    manifest = it_dir / "manifest.json"
    for p in (old_fct, old_npz, fresh_npz, ckpt, manifest):
        p.write_bytes(b"x" * 2048)
    os.utime(old_fct, (now - 3600, now - 3600))
    os.utime(old_npz, (now - 3600, now - 3600))
    os.utime(fresh_npz, (now - 60, now - 60))
    os.utime(ckpt, (now - 7200, now - 7200))

    res = harness.prune_stale_online_rl_shards(runs, min_free_gb=60.0, max_age_sec=900.0, now_ts=now, free_gb_override=20.0)
    assert res["pruned_files"] == 2
    assert not old_fct.exists() and not old_npz.exists()
    assert fresh_npz.exists() and ckpt.exists() and manifest.exists()


def test_infra_guard_cli_and_zero_llm_zero_torch(tmp_path: Path) -> None:
    src = (SCRIPTS_DIR / "fc_controller_harness.py").read_text(encoding="utf-8")
    for forbidden in ("codex", "claude", "PLATEAU_BREAKER", "COUNCIL_BACKSTOP", "inject_tmux_message", "fc_taste", "redteam_actions"):
        assert forbidden not in src

    # CLI --once --dry-run --budget-usd works cleanly
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import fc_lab_coord, fc_controller_harness; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "OK" in proc.stdout

    rc = harness.main([
        "--once", "--dry-run", "--poll-sec", "60", "--tmux-session", "nonexistent_test_sess",
        "--budget-usd", "500.0", "--repo-dir", str(tmp_path),
        "--ledger", str(tmp_path / "l.jsonl"), "--claims-dir", str(tmp_path / "claims"),
        "--queue-path", str(tmp_path / "q.jsonl"), "--state", str(tmp_path / "s.json"),
        "--decisions", str(tmp_path / "d.jsonl"),
    ])
    assert rc == 0


def test_list_gcp_vms_returns_none_on_error_and_preserves_orphan_tracking_and_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, orphan_vm_min_polls=2, orphan_vm_grace_min=9.0)

    # 1. list_gcp_vms returns None on non-zero exit code and on malformed JSON (never [])
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (1, "", "gcloud error"))
    assert harness.list_gcp_vms(cfg) is None
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (0, "{not valid json", ""))
    assert harness.list_gcp_vms(cfg) is None
    monkeypatch.setattr(harness, "_run_cmd", lambda cmd, timeout=25: (0, "[]", ""))
    assert harness.list_gcp_vms(cfg) == []

    # 2. Poll 1 establishes orphan tracking + live spend; Poll 2 gets vms=None -> MUST preserve both!
    t0 = 1_765_500_000.0
    vms = [
        {"name": "civ5-rl-orphan", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
    ]
    stopped = []
    r1 = harness.run_once(
        cfg, now_ts=t0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert r1["vms_list_ok"] is True
    assert stopped == []

    # Advance 5 min to accrue some live burn (still under 9 min grace)
    r1b = harness.run_once(
        cfg, now_ts=t0 + 300.0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == []
    state_before = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert "civ5-rl-orphan" in state_before["unclaimed_running_since"]
    assert state_before["unclaimed_running_polls"]["civ5-rl-orphan"] == 2
    spend_before = r1b["budget"]["effective_spend_usd"]
    assert spend_before > 0.0

    # Poll 3: gcloud list fails (returns None) -> skip reaping, preserve orphan tracking & last-known spend!
    r_err = harness.run_once(
        cfg, now_ts=t0 + 600.0, list_vms_fn=lambda _c: None,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert r_err["vms_list_ok"] is False
    assert r_err["reaped_vms"] == []
    assert stopped == []
    assert r_err["budget"]["effective_spend_usd"] == pytest.approx(spend_before)
    state_after = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert state_after["unclaimed_running_since"] == state_before["unclaimed_running_since"]
    assert state_after["unclaimed_running_polls"] == state_before["unclaimed_running_polls"]


def test_budget_halt_writes_halt_lock_before_stopping_vms(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.ledger_path.write_text(json.dumps({"compute_usd": 1035.0}) + "\n", encoding="utf-8")
    t0 = 1_765_600_000.0
    vms = [
        {"name": "civ5-rl-train-1", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "fc-rl-spot-burst-1", "zone": "us-central1-b", "machineType": "n2d-highcpu-96", "status": "RUNNING"},
    ]
    lock_existed_at_teardown: list[tuple[str, bool]] = []

    def _stop(_c, name, _z):
        lock_existed_at_teardown.append((name, cfg.budget_halt_lock_path.is_file()))
        return True

    def _delete(_c, name, _z):
        lock_existed_at_teardown.append((name, cfg.budget_halt_lock_path.is_file()))
        return True

    res = harness.run_once(
        cfg,
        now_ts=t0,
        list_vms_fn=lambda _c: vms,
        stop_vm_fn=_stop,
        delete_vm_fn=_delete,
        alive_fn=lambda _s: True,
        free_gb_override=100.0,
    )
    assert res["budget_halted"] is True
    assert set(lock_existed_at_teardown) == {
        ("civ5-rl-train-1", True),
        ("fc-rl-spot-burst-1", True),
    }
    lock_data = json.loads(cfg.budget_halt_lock_path.read_text(encoding="utf-8"))
    assert set(lock_data["force_stopped_vms"]) == {"civ5-rl-train-1", "fc-rl-spot-burst-1"}


def test_reap_orphan_vms_rechecks_live_claim_right_before_stopping(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, orphan_vm_min_polls=2, orphan_vm_grace_min=9.0)
    t0 = 1_765_700_000.0
    vms = [
        {"name": "civ5-rl-fresh", "zone": "us-central1-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
    ]
    state = {
        "unclaimed_running_since": {"civ5-rl-fresh": t0 - 700.0},
        "unclaimed_running_polls": {"civ5-rl-fresh": 1},
    }
    # Simulate stale active_claims={} snapshot while a fresh live claim was written on disk right before stop!
    assert coord.claim_resource(cfg.claims_dir, "civ5-rl-fresh", owner="online_rl:new_arm", ttl_sec=1800.0, pid=os.getpid(), now_ts=t0) is True
    stopped = []
    reaped = harness.reap_orphan_vms(
        vms,
        active_claims={},
        now_ts=t0,
        state=state,
        cfg=cfg,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
    )
    assert reaped == []
    assert stopped == []
    assert "civ5-rl-fresh" not in state["unclaimed_running_since"]
    assert "civ5-rl-fresh" not in state["unclaimed_running_polls"]


def test_p0_6_sku_pricing_warm_shared_gpu_protection_and_stream_staging_preservation(tmp_path: Path) -> None:
    """Exact 44-VM SKU Spot pricing, warm GPU protection under active RL CPU claims, and stream_staging preservation."""
    # 1. Exact Spot hourly rates for all 9 SKU classes
    expected_rates = {
        "a2-highgpu-1g": 1.10,
        "g2-standard-16": 0.45,
        "n2d-highcpu-128": 0.58,
        "n2d-highcpu-96": 0.44,
        "n2-highcpu-96": 0.44,
        "n2d-highcpu-64": 0.29,
        "t2d-standard-60": 0.36,
        "c2-standard-60": 0.36,
        "c2d-highcpu-56": 0.34,
    }
    for sku, rate in expected_rates.items():
        assert harness.vm_hourly_rate_usd("civ5-rl-worker", sku) == pytest.approx(rate)

    # 2. Warm shared A100 / L4 MUST NOT be reaped while an online_rl or arch_factorial CPU claim is active
    cfg = _make_cfg(tmp_path, orphan_vm_min_polls=2, orphan_vm_grace_min=9.0)
    t0 = 1_765_900_000.0
    assert coord.claim_resource(
        cfg.claims_dir,
        "civ5-rl-exp4",
        owner="online_rl:armA_L64_bptt1:1234",
        ttl_sec=3600.0,
        pid=os.getpid(),
        note="online_rl_collect",
        now_ts=t0,
    ) is True
    vms = [
        {"name": "civ5-rl-exp4", "zone": "us-east4-a", "machineType": "n2d-highcpu-128", "status": "RUNNING"},
        {"name": "civ5-rl-learner", "zone": "us-central1-a", "machineType": "a2-highgpu-1g", "status": "RUNNING"},
        {"name": "civ5-rl-gpu-v2", "zone": "us-central1-a", "machineType": "g2-standard-16", "status": "RUNNING"},
    ]
    stopped: list[str] = []
    # Poll 1 + Poll 2 after 15 minutes (> 9 min grace): warm GPU VMs MUST stay untouched!
    harness.run_once(
        cfg, now_ts=t0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    r2 = harness.run_once(
        cfg, now_ts=t0 + 900.0, list_vms_fn=lambda _c: vms,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == []
    assert r2["reaped_vms"] == []

    # Once the RL CPU claim is released, normal orphan reaping resumes after grace window
    coord.release_claim(cfg.claims_dir, "civ5-rl-exp4", owner="online_rl:armA_L64_bptt1:1234")
    vms_only_gpu = [v for v in vms if v["name"] != "civ5-rl-exp4"]
    harness.run_once(
        cfg, now_ts=t0 + 1000.0, list_vms_fn=lambda _c: vms_only_gpu,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert stopped == []
    r_reap = harness.run_once(
        cfg, now_ts=t0 + 1600.0, list_vms_fn=lambda _c: vms_only_gpu,
        stop_vm_fn=lambda _c, n, _z: (stopped.append(n) or True),
        alive_fn=lambda _s: True, free_gb_override=100.0,
    )
    assert set(stopped) == {"civ5-rl-learner", "civ5-rl-gpu-v2"}
    assert set(r_reap["reaped_vms"]) == {"civ5-rl-learner", "civ5-rl-gpu-v2"}

    # 3. prune_stale_online_rl_shards scans runs/arch_factorial*/train/, strictly excludes stream_staging/,
    #    and never deletes files younger than max(max_age_sec, 1800)
    runs = tmp_path / "prune_runs"
    fac_iter = runs / "arch_factorial_2x2_v1" / "train" / "armB_varlen_bptt1" / "iter_0001"
    fac_staging = runs / "arch_factorial_2x2_v1" / "train" / "armB_varlen_bptt1" / "stream_staging" / "chunks"
    orl_staging = runs / "online_rl" / "lin2" / "stream_staging" / "chunks"
    for d in (fac_iter, fac_staging, orl_staging):
        d.mkdir(parents=True)

    now = 1_765_950_000.0
    old_fac_npz = fac_iter / "old_batch.npz"
    young_fac_npz = fac_iter / "young_batch.npz"  # 1200s old (< 1800s floor!)
    live_fac_chunk = fac_staging / "chunk_0001.npz"  # 7200s old, MUST NEVER be deleted!
    live_orl_chunk = orl_staging / "chunk_0002.npz"  # 7200s old, MUST NEVER be deleted!
    for p in (old_fac_npz, young_fac_npz, live_fac_chunk, live_orl_chunk):
        p.write_bytes(b"z" * 4096)
    os.utime(old_fac_npz, (now - 3600, now - 3600))
    os.utime(young_fac_npz, (now - 1200, now - 1200))
    os.utime(live_fac_chunk, (now - 7200, now - 7200))
    os.utime(live_orl_chunk, (now - 7200, now - 7200))

    res = harness.prune_stale_online_rl_shards(
        runs, min_free_gb=60.0, max_age_sec=900.0, now_ts=now, free_gb_override=15.0
    )
    assert res["pruned_files"] == 1
    assert not old_fac_npz.exists()
    assert young_fac_npz.exists()
    assert live_fac_chunk.exists()
    assert live_orl_chunk.exists()


