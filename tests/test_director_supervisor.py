"""Executable autonomy acceptance tests for `scripts/fc_director_supervisor.py`."""
from __future__ import annotations

import fcntl
import json
import sys
from pathlib import Path
from typing import List, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_director_supervisor as sup  # noqa: E402
import fc_lab_memory as mem  # noqa: E402


def _make_cfg(tmp_path: Path, **kw) -> sup.DirectorConfig:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    return sup.DirectorConfig(repo_dir=tmp_path, runs_dir=runs, **kw)


def test_exclusive_lock_prevents_duplicate_directors(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.lock_path is not None
    with cfg.lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        res = sup.run_cycle(cfg, now_ts=1_765_600_000.0)
        assert res["status"] == "locked_another_director_active"
        assert res["dispatched"] is False


def test_budget_halt_blocks_director_dispatch(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.budget_halt_lock_path is not None
    cfg.budget_halt_lock_path.write_text(json.dumps({"reason": "BUDGET_RESERVE_FLOOR_REACHED"}), encoding="utf-8")
    called: List[str] = []
    res = sup.run_cycle(
        cfg,
        now_ts=1_765_600_000.0,
        provider_runner=lambda p, *_a: (called.append(p) or True, "ok"),
    )
    assert res["status"] == "budget_halted"
    assert res["dispatched"] is False
    assert called == []


def test_provider_failover_and_all_exhausted_safe_mode(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, providers=("agy", "claude", "codex"), min_dispatch_cooldown_sec=0.0)
    calls: List[str] = []

    def failover_runner(prov: str, _prompt: str, _cwd: Path, _to: int, _log: Path) -> Tuple[bool, str]:
        calls.append(prov)
        if prov == "agy":
            return False, "provider_error:individual quota reached"
        if prov == "claude":
            return False, "rc=1:rate limit exceeded"
        return True, "ok"

    res = sup.run_cycle(cfg, now_ts=1_765_600_000.0, provider_runner=failover_runner)
    assert res["status"] == "dispatched_ok"
    assert res["dispatched"] is True
    assert res["provider"] == "codex"
    assert calls == ["agy", "claude", "codex"]

    # Now simulate ALL providers exhausted -> MUST enter safe_mode cleanly without crashing!
    res2 = sup.run_cycle(
        cfg,
        now_ts=1_765_600_100.0,
        provider_runner=lambda p, *_a: (False, f"provider_error:quota exceeded ({p})"),
    )
    assert res2["status"] == "all_providers_exhausted_safe_mode"
    assert res2["dispatched"] is False
    assert res2["provider"] is None
    st = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert st["consecutive_failures"] == 1


def test_completed_wave_and_open_bug_trigger_once_and_rotate_audit(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, audit_interval_hours=4.0, min_dispatch_cooldown_sec=600.0)
    assert cfg.runs_dir is not None and cfg.registry_db is not None
    # Active running wave prevents idle trigger; completed wave + open bug MUST trigger!
    act_dir = cfg.runs_dir / "online_rl" / "wave_active"
    fin_dir = cfg.runs_dir / "online_rl" / "wave_done"
    act_dir.mkdir(parents=True)
    fin_dir.mkdir(parents=True)
    (act_dir / "manifest.json").write_text(json.dumps({"lineage_id": "wave_active", "status": "running", "iteration": 3}), encoding="utf-8")
    (fin_dir / "manifest.json").write_text(json.dumps({"lineage_id": "wave_done", "status": "completed", "iteration": 14, "accepted_steps": 12}), encoding="utf-8")

    # Log a real open bug in isolated SQLite scientific_registry.db
    mem.init_db(cfg.registry_db)
    mem.record_bug(
        title="Continuous verifier detected cp_leak",
        severity="P0",
        category="engine",
        reproducer="seed 980001",
        status="OPEN",
        db_path=cfg.registry_db,
    )

    prompts_seen: List[str] = []

    def ok_runner(prov: str, prompt: str, _cwd: Path, _to: int, _log: Path) -> Tuple[bool, str]:
        prompts_seen.append(prompt)
        return True, "ok"

    t0 = 1_765_600_000.0
    # Touch active & finished manifests so they are fresh relative to t0
    import os
    os.utime(act_dir / "manifest.json", (t0 - 10, t0 - 10))
    os.utime(fin_dir / "manifest.json", (t0 - 20, t0 - 20))
    # Also add an archived 72h-old completed wave -> MUST be ignored by 24h cutoff!
    old_dir = cfg.runs_dir / "online_rl" / "wave_ancient"
    old_dir.mkdir(parents=True)
    (old_dir / "manifest.json").write_text(json.dumps({"lineage_id": "wave_ancient", "status": "completed", "iteration": 5}), encoding="utf-8")
    os.utime(old_dir / "manifest.json", (t0 - 72 * 3600, t0 - 72 * 3600))

    r1 = sup.run_cycle(cfg, now_ts=t0, provider_runner=ok_runner)
    assert r1["dispatched"] is True
    assert any("finished_waves:1" in x for x in r1["reasons"])
    assert any("new_open_bugs:1" in x for x in r1["reasons"])
    assert any("rotating_audit:0" in x for x in r1["reasons"])
    assert "wave_done" in prompts_seen[0] and "Continuous verifier detected cp_leak" in prompts_seen[0]

    # Immediately polling again 2 minutes later: same wave & bug are handled, active wave running -> NO duplicate dispatch!
    os.utime(act_dir / "manifest.json", (t0 + 110, t0 + 110))
    r2 = sup.run_cycle(cfg, now_ts=t0 + 120.0, provider_runner=ok_runner)
    assert r2["dispatched"] is False
    assert r2["status"] == "idle_waves_running"

    # 4.5 hours later: rotating audit cursor MUST advance from 0 -> 1 automatically!
    t_later = t0 + 4.5 * 3600.0
    os.utime(act_dir / "manifest.json", (t_later - 10, t_later - 10))
    r3 = sup.run_cycle(cfg, now_ts=t_later, provider_runner=ok_runner)
    assert r3["dispatched"] is True
    assert any("rotating_audit:1" in x for x in r3["reasons"])
    assert sup.ROTATING_AUDIT_SURFACES[1] in prompts_seen[-1]
