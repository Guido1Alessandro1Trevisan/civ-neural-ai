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

import fc_council_runner as council  # noqa: E402
import fc_director_supervisor as sup  # noqa: E402
import fc_lab_memory as mem  # noqa: E402
import numpy as np  # noqa: E402


def _make_cfg(tmp_path: Path, **kw) -> sup.DirectorConfig:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    kw.setdefault("enable_councils", False)
    kw.setdefault("enable_specialists", False)
    return sup.DirectorConfig(repo_dir=tmp_path, runs_dir=runs, **kw)


def test_detached_fleet_claims_prevent_false_idle_dispatch(tmp_path: Path) -> None:
    import os
    from fc_lab_coord import claim_resource

    cfg = _make_cfg(tmp_path)
    now = 1_765_600_000.0
    cfg.state_path.write_text(json.dumps({"last_audit_ts": now}))
    claims = cfg.runs_dir / "claims"
    es = f"fc_es_policy_opt:arb1018_g03:{os.getpid()}"
    for name, owner in (("cpu1", es), ("cpu2", es), ("gpu", "online_rl:hbrl_real")):
        assert claim_resource(claims, name, owner, pid=os.getpid(), now_ts=now, ttl_sec=90,
                              budget_halt_path=cfg.budget_halt_lock_path)
    active, done = sup.scan_online_rl_waves(cfg.runs_dir, now_ts=now)
    assert {a["lineage_id"]: a["claim_count"] for a in active} == {es: 2, "online_rl:hbrl_real": 1}
    assert not done
    result = sup.run_cycle(cfg, now_ts=now, provider_runner=lambda *_: (True, "unexpected"))
    assert not result["dispatched"] and not result["reasons"]

    # The GPU lineage now has a manifest. Count it once and still report ES.
    mp = cfg.runs_dir / "online_rl" / "hbrl_real" / "manifest.json"
    mp.parent.mkdir(parents=True)
    mp.write_text(json.dumps({"status": "running"}))
    active, _ = sup.scan_online_rl_waves(cfg.runs_dir, now_ts=now)
    assert sorted(w["lineage_id"] for w in active) == [es, "hbrl_real"]
    mp.unlink()
    assert sup.scan_online_rl_waves(cfg.runs_dir, now_ts=now + 91) == ([], [])
    assert len(list(claims.glob("*.json"))) == 3  # Read-only, including expired leases.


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
    mem.record_audit_coverage(
        surface=sup.ROTATING_AUDIT_SURFACES[0],
        council_kind="bug_hunting",
        providers="claude,codex",
        db_path=cfg.registry_db,
    )
    r3 = sup.run_cycle(cfg, now_ts=t_later, provider_runner=ok_runner)
    assert r3["dispatched"] is True
    assert any("rotating_audit:1" in x for x in r3["reasons"])
    assert sup.ROTATING_AUDIT_SURFACES[1] in prompts_seen[-1]


def test_two_stage_council_rotates_models_enforces_stage1_isolation_and_tracks_coverage(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    db = runs / "scientific_registry.db"
    mem.init_db(db)

    # Create a synthetic consumed training batch with heavy Prince & early-turn skew
    bdir = runs / "online_rl" / "wave_test" / "iter_0001"
    bdir.mkdir(parents=True)
    npz_p = bdir / "batch.npz"
    np.savez(
        npz_p,
        decision_id=np.arange(100, dtype=np.int64),
        diff_id=np.array([0] * 75 + [1] * 25, dtype=np.uint8),
        turn=np.array([20] * 60 + [150] * 30 + [260] * 10, dtype=np.int16),
        sub_id=np.array([11] * 80 + [3] * 20, dtype=np.uint8),
        world_len=np.array([64] * 70 + [128] * 30, dtype=np.int16),
        episode_id=np.array([1] * 50 + [2] * 25 + [3] * 25, dtype=np.int64),
        official_outcome=np.array([1] * 50 + [0] * 50, dtype=np.int8),
    )

    # 1. Verify multi-dimensional batch distribution auditor
    audit = council.audit_batch_distribution(npz_p)
    assert audit["ok"] is True
    assert audit["diff_row_share"] == {"prince": 0.75, "king": 0.25}
    assert audit["game_stage_share"]["early_t0_99"] == 0.6
    assert audit["game_stage_share"]["late_t200_plus"] == 0.1
    assert audit["top_subsystem_share"]["sub_11"] == 0.8
    assert audit["ep_len_mean_by_diff"] == {"prince": 37.5, "king": 25.0}

    # 2. Verify model rotation across cycles
    assert council.select_rotated_pair(0) == ("claude", "codex")
    assert council.select_rotated_pair(1) == ("codex", "claude")

    # 3. Run Stage-1 independent + Stage-2 adversarial cross-examination (cycle 0 & cycle 1)
    seen_calls: List[Tuple[str, str]] = []

    def fake_agent(provider: str, prompt: str, _cwd: Path, _timeout: int) -> Tuple[bool, str, str]:
        seen_calls.append((provider, prompt))
        if "Stage-1 Seat 1" in prompt:
            return True, provider, f"UNIQUE_SEAT1_FINDING_BY_{provider}"
        if "Stage-1 Seat 2" in prompt:
            return True, provider, f"UNIQUE_SEAT2_FINDING_BY_{provider}"
        return True, provider, f"CROSS_EXAM_BY_{provider}"

    d0 = council.run_two_stage_council(
        kind="bug_hunting",
        repo_dir=tmp_path,
        runs_dir=runs,
        registry_db=db,
        cycle_idx=0,
        context_summary="test cycle 0",
        agent_runner=fake_agent,
    )
    assert d0["surface"] == council.BUG_AUDIT_SURFACES[0]
    assert [s["requested_provider"] for s in d0["seats"]] == ["claude", "codex"]
    assert d0["batch_distribution_audit"]["diff_row_share"]["prince"] == 0.75
    assert Path(d0["report_path"]).is_file()

    # Stage-1 prompts MUST NOT contain the sibling's finding; Stage-2 prompts MUST contain both!
    s1_prompts = [p for _, p in seen_calls if "Stage-1 Seat" in p]
    s2_prompts = [p for _, p in seen_calls if "Stage-2 Cross-Examiner" in p]
    assert len(s1_prompts) == 2 and len(s2_prompts) == 2
    assert all("UNIQUE_SEAT1_FINDING" not in p and "UNIQUE_SEAT2_FINDING" not in p for p in s1_prompts)
    assert all("UNIQUE_SEAT1_FINDING_BY_claude" in p and "UNIQUE_SEAT2_FINDING_BY_codex" in p for p in s2_prompts)

    # 4. Next cycle MUST automatically pick surface #1 (least recently audited) AND rotate models!
    d1 = council.run_two_stage_council(
        kind="bug_hunting",
        repo_dir=tmp_path,
        runs_dir=runs,
        registry_db=db,
        cycle_idx=1,
        context_summary="test cycle 1",
        agent_runner=fake_agent,
    )
    assert d1["surface"] == council.BUG_AUDIT_SURFACES[1]
    assert [s["requested_provider"] for s in d1["seats"]] == ["codex", "claude"]


def test_supervisor_runs_both_councils_and_injects_dossiers_into_director(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enable_councils=True, audit_interval_hours=2.0, min_dispatch_cooldown_sec=0.0)
    assert cfg.runs_dir is not None and cfg.registry_db is not None
    mem.init_db(cfg.registry_db)
    fin_dir = cfg.runs_dir / "online_rl" / "wave10a"
    fin_dir.mkdir(parents=True)
    (fin_dir / "manifest.json").write_text(json.dumps({"lineage_id": "wave10a", "status": "completed", "iteration": 14}), encoding="utf-8")

    councils_called: List[str] = []
    director_prompts: List[str] = []

    def fake_council(**kw):
        councils_called.append(kw["kind"])
        return {
            "kind": kw["kind"],
            "surface": kw.get("surface") or "research",
            "report_path": f"/tmp/{kw['kind']}.json",
            "seats": [{"seat": 1, "used_provider": "claude"}, {"seat": 2, "used_provider": "codex"}],
            "batch_distribution_audit": {"ok": True},
            "stage2_cross_exam": {"Seat 1": f"DISPROVED_CLAIM_{kw['kind']}"},
        }

    res = sup.run_cycle(
        cfg,
        now_ts=1_765_600_000.0,
        provider_runner=lambda p, prompt, *_a: (director_prompts.append(prompt) or True, "ok"),
        council_runner=fake_council,
    )
    assert res["dispatched"] is True
    assert councils_called == ["bug_hunting", "scientific_research"]
    assert "DISPROVED_CLAIM_bug_hunting" in director_prompts[0]
    assert "DISPROVED_CLAIM_scientific_research" in director_prompts[0]
    assert "NEVER accept Council consensus as proof" in director_prompts[0]
    assert "docs/LAB_BOOK.md" in director_prompts[0]

    # Add 3 consecutive NO-PROMOTE evals -> MUST trip PROGRESS SELF-AWARENESS ALARM!
    for i in range(3):
        mem.record_experiment(
            tag=f"wave_{i}_k72", win_rate_pct=2.78, verdict="NO-PROMOTE", db_path=cfg.registry_db
        )
    pa = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa["stagnation_alarm"] is True
    assert pa["consecutive_no_promote"] == 3
    p_alarm = sup.build_director_prompt(
        cfg, reasons=["finished_waves:1"], active_waves=[], newly_finished=[],
        new_bugs=[], audit_surface=None, budget_state={}, progress_awareness=pa,
    )
    assert "PROGRESS SELF-AWARENESS ALARM" in p_alarm

    # Regression (Council Seat 2 bug): 36-game screen WR must not overwrite >=100-game replicate WR
    mem.record_experiment(
        tag="v13_rep_819",
        win_rate_pct=20.76,
        verdict="NO-PROMOTE",
        config={"total_games": 819},
        db_path=cfg.registry_db,
    )
    mem.record_experiment(
        tag="v13_screen_36",
        win_rate_pct=33.33,
        verdict="NO-PROMOTE",
        config={"total_games": 36},
        db_path=cfg.registry_db,
    )
    pa2 = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa2["best_recent_wr_pct"] == 20.76
    assert pa2["best_recent_wr_n_games"] == 819
    assert pa2["best_screen_wr_pct"] == 33.33


def test_supervisor_runs_specialists_and_injects_digest_into_councils_and_director(tmp_path: Path) -> None:
    assert sup.DirectorConfig(repo_dir=tmp_path).enable_specialists is True

    cfg = _make_cfg(
        tmp_path,
        enable_councils=True,
        enable_specialists=True,
        audit_interval_hours=2.0,
        min_dispatch_cooldown_sec=0.0,
    )
    assert cfg.runs_dir is not None and cfg.registry_db is not None
    mem.init_db(cfg.registry_db)
    fin_dir = cfg.runs_dir / "online_rl" / "wave14a"
    fin_dir.mkdir(parents=True)
    (fin_dir / "manifest.json").write_text(
        json.dumps({"lineage_id": "wave14a", "status": "completed", "iteration": 14, "engine_sha256": "deadbeef12345678"}),
        encoding="utf-8",
    )
    (cfg.runs_dir / "budget_state.json").write_text(
        json.dumps({"total_budget_usd": 750.0, "remaining_budget_usd": 340.0, "reserve_floor_usd": 20.0}),
        encoding="utf-8",
    )

    council_contexts: List[Tuple[str, str]] = []
    director_prompts: List[str] = []

    def fake_council(**kw):
        council_contexts.append((kw["kind"], kw["context_summary"]))
        return {
            "kind": kw["kind"],
            "surface": kw.get("surface") or "research",
            "report_path": f"/tmp/{kw['kind']}.json",
            "seats": [{"seat": 1, "used_provider": "claude"}, {"seat": 2, "used_provider": "codex"}],
            "batch_distribution_audit": {"ok": True},
            "stage2_cross_exam": {"Seat 1": f"OK_{kw['kind']}"},
        }

    # Run real specialist Layer-1 pre-digesters with enable_llm=False to verify full end-to-end wiring
    import fc_specialist_analysts as specialists

    res = sup.run_cycle(
        cfg,
        now_ts=1_765_700_000.0,
        provider_runner=lambda p, prompt, *_a: (director_prompts.append(prompt) or True, "ok"),
        council_runner=fake_council,
        specialist_runner=lambda **kw: specialists.run_due_specialists(enable_llm=False, **kw),
    )
    assert res["dispatched"] is True
    assert "subsystem_obs_action_scout" in res["specialists_ran"]
    assert "eval_control_budget_referee" in res["specialists_ran"]

    # Both councils MUST receive the compact specialist digest in ctx_summary
    assert len(council_contexts) == 2
    for _kind, ctx in council_contexts:
        assert "ALWAYS-ON SPECIALIST ANALYSTS DIGEST" in ctx
        assert "eval_control_budget_referee" in ctx
        assert "rem=$340.0" in ctx

    # Cloud Research Director prompt MUST also include the specialist digest directly
    assert "ALWAYS-ON SPECIALIST ANALYSTS DIGEST" in director_prompts[0]
    assert "subsystem_obs_action_scout" in director_prompts[0]
    assert "eval_control_budget_referee" in director_prompts[0]

    # Direct build_director_prompt test with explicit specialist_digest
    p_direct = sup.build_director_prompt(
        cfg,
        reasons=["finished_waves:1"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={},
        specialist_digest="ALWAYS-ON SPECIALIST ANALYSTS DIGEST\n- [search_teacher_curriculum] verdict=DISTILL_CHECK",
    )
    assert "verdict=DISTILL_CHECK" in p_direct


def test_prediction_calibration_loop_and_director_self_scorecard(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enable_councils=False, enable_specialists=False, min_dispatch_cooldown_sec=0.0)
    assert cfg.registry_db is not None
    mem.init_db(cfg.registry_db)

    r1 = mem.record_prediction(
        tag="macro_branch_v1",
        hypothesis="Expansion+NC macro branch lifts T100 sci by >=25%",
        p_success=0.70,
        expected_metric="T100 sci >= 50",
        key_assumptions="NC timing transfers on Quick speed",
        falsification_criteria="T100 sci < 42 on paired 36 seeds",
        expected_cost_usd=1.2,
        expected_info_gain=4.0,
        db_path=cfg.registry_db,
    )
    assert r1["expected_ig_per_usd"] == round(4.0 / 1.2, 4)
    pred_file = cfg.registry_db.parent / "research_predictions.jsonl"
    orig_first_line = pred_file.read_text(encoding="utf-8").splitlines()[0]
    r2 = mem.record_prediction(
        tag="anti_dogma_ppo_probe",
        hypothesis="Revisit PPO after macro imitation lifts base wins >=10%",
        p_success=0.30,
        expected_metric="King WR +5pp",
        expected_cost_usd=2.0,
        exploration_arm=True,
        db_path=cfg.registry_db,
    )
    assert r1["status"] == "PENDING"
    assert r2["exploration_arm"] is True

    res1 = mem.resolve_prediction(
        r1["pred_id"],
        observed_metric="T100 sci 39 (failed)",
        succeeded=False,
        actual_cost_usd=1.5,
        confounded=False,
        repeated_mistake=False,
        contradictory_evidence="Archipelago maps showed no T100 sci lift",
        lesson_learned="Test distillation transfer before scaling macro search",
        db_path=cfg.registry_db,
    )
    assert res1["brier_score"] == 0.49  # (0.7 - 0.0)^2
    # Immutability check: original PREDICT line is untouched; RESOLVE was appended separately
    raw_lines = pred_file.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3
    assert raw_lines[0] == orig_first_line
    assert json.loads(raw_lines[2])["event"] == "RESOLVE"

    cal = mem.summarize_researcher_calibration(db_path=cfg.registry_db)
    assert cal["n_total"] == 2
    assert cal["n_resolved"] == 1
    assert cal["n_valid_resolved"] == 1
    assert cal["n_pending"] == 1
    assert cal["valid_execution_rate"] == 1.0
    assert cal["mean_brier_score"] == 0.49
    assert cal["calibration_gap"] == 0.7
    assert cal["exploration_share"] == 0.5
    assert cal["confounded_count"] == 0
    assert cal["contradictions_logged"] == 1

    # Confounded run counts against valid_execution_rate/confounded_count, NOT scientific Brier calibration
    mem.resolve_prediction(
        r2["pred_id"],
        observed_metric="buggy arm",
        succeeded=False,
        actual_cost_usd=1.0,
        confounded=True,
        lesson_learned="local smoke first",
        db_path=cfg.registry_db,
    )
    cal2 = mem.summarize_researcher_calibration(db_path=cfg.registry_db)
    assert cal2["n_resolved"] == 2
    assert cal2["n_valid_resolved"] == 1
    assert cal2["confounded_count"] == 1
    assert cal2["valid_execution_rate"] == 0.5
    assert cal2["mean_brier_score"] == 0.49  # unchanged by confounded run!

    # CLI smoke check
    rc = mem.main(["--db", str(cfg.registry_db), "--calibration"])
    assert rc == 0

    # Prompt wiring includes RESEARCH_TASTE.md, STRATEGY_REGISTRY.jsonl, and RESEARCHER SELF-SCORECARD
    prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 330.0},
        researcher_calibration=cal,
    )
    assert "docs/RESEARCH_TASTE.md" in prompt
    assert "docs/STRATEGY_REGISTRY.jsonl" in prompt
    assert "RESEARCHER SELF-SCORECARD" in prompt
    assert '"mean_brier_score": 0.49' in prompt


def test_research_taste_and_strategy_registry_schema() -> None:
    repo = Path(__file__).resolve().parents[1]
    taste = repo / "docs" / "RESEARCH_TASTE.md"
    reg = repo / "docs" / "STRATEGY_REGISTRY.jsonl"
    assert taste.is_file()
    assert len(taste.read_text(encoding="utf-8").splitlines()) <= 300
    assert reg.is_file()
    rows = [json.loads(line) for line in reg.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 6
    required = {"id", "title", "domain", "hypothesis", "status", "evidence"}
    for row in rows:
        assert required.issubset(row.keys())


def test_level2_independent_research_critic_digest_and_strategic_autonomy(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    db = runs / "scientific_registry.db"
    mem.init_db(db)

    # Seed two consecutive failed predictions + handoff + lab book tail so the inline critic digest has live evidence
    preds = [
        {"event": "RESOLVE", "tag": "m11_trade_val971", "succeeded": False, "actual_cost_usd": 0.35, "observed_metric": "25 vs 21 wins; T150 pop -0.48", "lesson_learned": "trade priority did not lift pop"},
        {"event": "RESOLVE", "tag": "m12_happyexpand_val971", "succeeded": False, "actual_cost_usd": 0.35, "observed_metric": "29 vs 21 wins; unhappy +5.95", "lesson_learned": "threshold guard kept early unhappiness"},
    ]
    (runs / "research_predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    (runs / "HANDOFF.md").write_text("# Handoff\n\n## State at 2026-12-11 — MACRO=3 is 15.5% across 864 fresh games\n- Ready for shadow-label DAgger.\n", encoding="utf-8")
    (tmp_path / "docs" / "LAB_BOOK.md").write_text("- 2026-12-11: Nine governor tweaks yielded zero replicated win gains.\n", encoding="utf-8")

    digest = council.build_inline_research_critic_digest(tmp_path, runs)
    assert "consecutive_failed=2" in digest
    assert "m11_trade_val971" in digest
    assert "m12_happyexpand_val971" in digest
    assert "MACRO=3 is 15.5%" in digest
    assert "Nine governor tweaks" in digest

    # Verify Scientific Research Council injects the inline digest into Stage-1 Seat 2 (Independent Research Critic)
    seen_prompts: List[str] = []

    def fake_agent(provider: str, prompt: str, _cwd: Path, _timeout: int) -> Tuple[bool, str, str]:
        seen_prompts.append(prompt)
        return True, provider, "CRITIC_CHALLENGE_OK"

    d = council.run_two_stage_council(
        kind="scientific_research",
        repo_dir=tmp_path,
        runs_dir=runs,
        registry_db=db,
        cycle_idx=0,
        context_summary="budget_remaining=$357",
        agent_runner=fake_agent,
    )
    assert d["seats"][1]["role"] == "Independent Research Critic & Paradigm Challenger"
    seat2_stage1 = [p for p in seen_prompts if "LEVEL-2 INDEPENDENT RESEARCH CRITIC" in p]
    assert len(seat2_stage1) == 1
    assert "INLINE EMPIRICAL RESEARCH DIGEST" in seat2_stage1[0]
    assert "consecutive_failed=2" in seat2_stage1[0]

    # Verify Director prompt codifies Option A dual benchmarks, full strategic autonomy, $40 tranche, and no stale Wave-14 mandate
    cfg = _make_cfg(tmp_path)
    prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 694.45, "total_budget_usd": 1350.0, "reserve_floor_usd": 20.0},
        progress_awareness={"stagnation_alarm": True, "consecutive_no_promote": 10, "best_recent_wr_pct": 15.5, "consecutive_flat_waves": 5},
    )
    assert "FULL STRATEGIC AUTONOMY" in prompt
    assert "strongest unrestricted legitimate agent" in prompt
    assert "strongest search-free neural agent" in prompt
    assert "Continuous Expert Iteration" in prompt
    assert "$1,550 cap / $20 hard floor" in prompt
    assert "UNLOCKED" in prompt and "$20 hard floor" in prompt
    assert "HIGH-VELOCITY PARALLEL THROUGHPUT" in prompt
    assert "certify Wave 14 binary" not in prompt


def test_fast_dispatch_throttles_redundant_scientific_council_and_runs_councils_in_parallel(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        enable_councils=True,
        min_dispatch_cooldown_sec=120.0,
        scientific_council_interval_sec=3600.0,
        audit_interval_hours=2.0,
    )
    council_calls: List[str] = []

    def fake_council(**kw):
        council_calls.append(kw["kind"])
        return {"kind": kw["kind"], "report_path": f"/tmp/{kw['kind']}.json", "seats": []}

    t0 = 1_797_000_000.0
    r1 = sup.run_cycle(
        cfg,
        now_ts=t0,
        provider_runner=lambda *_a: (True, "ok"),
        council_runner=fake_council,
    )
    assert r1["dispatched"] is True
    assert set(r1["councils"]) == {"bug_hunting", "scientific_research"}

    # 5 minutes later (past 120s cooldown, within 60-min council interval): dispatches immediately with ZERO council delay!
    council_calls.clear()
    r2 = sup.run_cycle(
        cfg,
        now_ts=t0 + 300.0,
        provider_runner=lambda *_a: (True, "ok"),
        council_runner=fake_council,
    )
    assert r2["dispatched"] is True
    assert r2["councils"] == []
    assert council_calls == []

    # 65 minutes later: scientific_research council runs again automatically!
    r3 = sup.run_cycle(
        cfg,
        now_ts=t0 + 3900.0,
        provider_runner=lambda *_a: (True, "ok"),
        council_runner=fake_council,
    )
    assert r3["dispatched"] is True
    assert r3["councils"] == ["scientific_research"]


def test_exp_queue_deterministic_dispatch_and_reserve_guard(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    halt = runs / "BUDGET_HALT.lock"
    dep_rc = runs / "prev.rc"
    qpath = runs / "exp_queue.jsonl"
    jobs = [
        {"id": "j1", "est_cost_usd": 0, "pred_id": "pred_0099", "cmd": "echo hi", "depends_on": ["runs/prev.rc"], "status": "queued"},
        {"id": "j_bad", "pred_id": "", "cmd": "echo no_pred", "status": "queued"},
    ]
    qpath.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    spawned: List[str] = []

    def fake_spawn(cmd: str, _cwd: Path, _log: Path) -> int:
        spawned.append(cmd)
        return 4242

    # Unmet dependency -> nothing launched
    assert sup.dispatch_ready_queue_jobs(runs, tmp_path, {"remaining_budget_usd": 330.0}, budget_halt_lock_path=halt, spawner=fake_spawn) == []

    # Dependency finished rc=0, but budget below $20 hard floor guard -> refused!
    dep_rc.write_text("0\n", encoding="utf-8")
    assert sup.dispatch_ready_queue_jobs(runs, tmp_path, {"remaining_budget_usd": 15.0}, budget_halt_lock_path=halt, spawner=fake_spawn) == []

    # Budget safe & dependency rc=0 -> launched once, j_bad skipped (no pred_id)
    out = sup.dispatch_ready_queue_jobs(runs, tmp_path, {"remaining_budget_usd": 330.0}, budget_halt_lock_path=halt, spawner=fake_spawn)
    assert len(out) == 1 and out[0]["id"] == "j1" and out[0]["pid"] == 4242
    assert spawned == ["echo hi"]

    # Second tick -> never double-launches!
    assert sup.dispatch_ready_queue_jobs(runs, tmp_path, {"remaining_budget_usd": 330.0}, budget_halt_lock_path=halt, spawner=fake_spawn) == []


def test_queue_observes_early_exit_without_relaunch(tmp_path):
    import os
    runs = tmp_path / "runs"
    runs.mkdir()
    q = runs / "exp_queue.jsonl"
    jobs = [{"id": "gate", "est_cost_usd": 0, "pred_id": "p", "cmd": "set -e; false; echo 0 > runs/gate.rc"},
            {"id": "eval", "pred_id": "p", "cmd": "true", "depends_on": ["runs/gate.rc"]}]
    q.write_text("".join(json.dumps(j) + "\n" for j in jobs))

    def tick():
        return sup.dispatch_ready_queue_jobs(runs, tmp_path, {"remaining_budget_usd": 399},
                                             budget_halt_lock_path=runs / "halt")

    started, = tick()
    os.waitpid(started["pid"], 0)
    assert tick() == []
    failed, dependent = map(json.loads, q.read_text().splitlines())
    assert failed["status"] == "failed" and failed["exit_code"] == "1"
    assert not (runs / "gate.rc").exists()
    assert dependent.get("status", "queued") == "queued"
    assert tick() == []


def test_queue_reconciles_late_detached_results_without_relaunch(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    q = runs / "exp_queue.jsonl"
    jobs = [
        {"id": name, "pred_id": "p", "cmd": "true", "pid": 123,
         "status": "launched", "queue_rc": str(runs / (name + ".rc"))}
        for name in ("ok", "bad", "missing")
    ]
    q.write_text("".join(json.dumps(j) + "\n" for j in jobs))

    def gone(pid, sig):
        assert (pid, sig) == (123, 0)
        raise ProcessLookupError

    def tick():
        assert sup.dispatch_ready_queue_jobs(
            runs, tmp_path, {"remaining_budget_usd": 399},
            budget_halt_lock_path=runs / "halt",
            spawner=lambda *_: sys.exit("must never respawn"),
        ) == []
        return [json.loads(line) for line in q.read_text().splitlines()]

    monkeypatch.setattr(sup.os, "kill", gone)
    assert all(j["status"] == "exited_unknown" for j in tick())
    # A detached child can publish the real result after the wrapper exits.
    (runs / "ok.rc").write_text("0\n")
    (runs / "bad.rc").write_text("17\n")
    (runs / "missing.rc").touch()
    ok, bad, missing = tick()
    assert (ok["status"], ok["exit_code"]) == ("completed", "0")
    assert (bad["status"], bad["exit_code"]) == ("failed", "17")
    assert missing["status"] == "exited_unknown"
    assert tick() == [ok, bad, missing]


def test_certificate_scripts_do_not_shadow_stdlib_queue(tmp_path: Path) -> None:
    # Python puts a directly launched script's directory first. Probe that
    # directory without importing anything that might submit work or edit pins.
    from importlib.machinery import PathFinder

    def shadowing_scripts(runs: Path):
        return [p for p in runs.glob("*/cert.py")
                if PathFinder.find_spec("queue", [str(p.parent)]) is not None]

    job = tmp_path / "job"
    job.mkdir()
    (job / "cert.py").touch()
    (job / "queue.py").write_text("raise RuntimeError('unexpected import')")
    assert shadowing_scripts(tmp_path) == [job / "cert.py"]
    assert not shadowing_scripts(SCRIPTS_DIR.parent / "runs")


def test_provider_health_demotion_skips_timed_out_provider_and_recovers(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        providers=("codex", "claude", "agy"),
        provider_cooldown_sec=3600.0,
        enable_councils=False,
        enable_specialists=False,
        min_dispatch_cooldown_sec=0.0,
    )
    calls: List[str] = []

    def runner1(prov: str, _prompt: str, _cwd: Path, _to: int, _log: Path) -> Tuple[bool, str]:
        calls.append(prov)
        if prov == "codex":
            return False, "timeout:1200s"
        return True, "ok"

    t0 = 1_770_000_000.0
    r1 = sup.run_cycle(cfg, now_ts=t0, provider_runner=runner1)
    assert r1["provider"] == "claude"
    assert calls == ["codex", "claude"]

    # 10 min later, codex is still on cooldown -> claude MUST be tried FIRST (skipping codex!)
    calls.clear()
    r2 = sup.run_cycle(cfg, now_ts=t0 + 600.0, provider_runner=runner1)
    assert r2["provider"] == "claude"
    assert calls == ["claude"]

    # After 61 min, codex cooldown expires -> codex is tried first again
    calls.clear()
    r3 = sup.run_cycle(
        cfg,
        now_ts=t0 + 3660.0,
        provider_runner=lambda prov, *_a: (calls.append(prov) or True, "ok"),
    )
    assert r3["provider"] == "codex"
    assert calls == ["codex"]


def test_bug207_stagnation_alarm_excludes_standalone_baselines_and_invalid_panels(tmp_path: Path) -> None:
    """Bug #207: standalone NO_CHAMPION_BASELINE baselines and invalid CP_LEAK_FAIL panels
    must not inflate consecutive_no_promote or cohort_stagnation_detected."""
    db_path = tmp_path / "reg.db"
    mem.init_db(db_path)

    # 1. Standalone baseline evals (eval_summary.json has NO_CHAMPION_BASELINE)
    for i in range(4):
        od = tmp_path / f"base_{i}"
        od.mkdir()
        (od / "eval_summary.json").write_text(
            json.dumps({"promotion_gate": {"verdict": "NO-PROMOTE", "reasons": ["NO_CHAMPION_BASELINE"]}}),
            encoding="utf-8",
        )
        mem.record_experiment(
            tag=f"baseline_emperor_{i}",
            win_rate_pct=13.33,
            verdict="NO-PROMOTE",
            config={"mode": "sealed", "difficulties": ["emperor"], "out_dir": str(od), "total_games": 360},
            db_path=db_path,
        )

    # 2. Invalid panel (CP_LEAK_FAIL / failed_games > 0) must be excluded from comparable waves
    od_bad = tmp_path / "bad_deity"
    od_bad.mkdir()
    (od_bad / "eval_summary.json").write_text(
        json.dumps(
            {
                "promotion_gate": {
                    "verdict": "NO-PROMOTE",
                    "reasons": ["CP_LEAK_FAIL(total_cp_leak=0, missing_audit=14, invalid_games=14)", "NO_CHAMPION_BASELINE"],
                }
            }
        ),
        encoding="utf-8",
    )
    mem.record_experiment(
        tag="deity_invalid_panel",
        win_rate_pct=0.0,
        verdict="NO-PROMOTE",
        config={"mode": "sealed", "difficulties": ["deity"], "out_dir": str(od_bad), "total_games": 360},
        db_path=db_path,
    )

    pa = sup.summarize_progress_self_awareness(db_path)
    assert pa["consecutive_no_promote"] == 0, f"Standalone baselines inflated streak: {pa}"
    assert pa["excluded_non_promotion_evals"] == 4

    # 3. Genuine paired promotion failures (with champion baseline) MUST still trigger the alarm
    for i in range(3):
        od = tmp_path / f"paired_{i}"
        od.mkdir()
        (od / "eval_summary.json").write_text(
            json.dumps({"promotion_gate": {"verdict": "NO-PROMOTE", "reasons": ["PAIRED_CI_NOT_POSITIVE"]}}),
            encoding="utf-8",
        )
        mem.record_experiment(
            tag=f"paired_cand_{i}",
            win_rate_pct=14.0,
            verdict="NO-PROMOTE",
            config={"mode": "sealed", "difficulties": ["emperor"], "out_dir": str(od), "total_games": 360},
            db_path=db_path,
        )
    pa2 = sup.summarize_progress_self_awareness(db_path)
    assert pa2["consecutive_no_promote"] == 3
    assert pa2["stagnation_alarm"] is True


def test_plateau_telemetry_and_anti_plateau_pivot_prompt_injection(tmp_path: Path) -> None:
    """Plateau telemetry reads research_predictions.jsonl + HANDOFF.md and forces Anti-Plateau Pivot + ES Early-Stop rules."""
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None and cfg.handoff_path is not None
    ledger = [
        {"event": "PREDICT", "pred_id": "pred_0151", "tag": "v17_champ_head_v3_es", "exploration_arm": False},
        {"event": "RESOLVE", "pred_id": "pred_0151", "tag": "v17_champ_head_v3_es", "succeeded": True, "confounded": False, "actual_cost_usd": 20.0},
        {"event": "PREDICT", "pred_id": "pred_0153", "tag": "v17_immortal_head_v3_es", "exploration_arm": False},
        {"event": "RESOLVE", "pred_id": "pred_0153", "tag": "v17_immortal_head_v3_es", "succeeded": False, "confounded": False, "actual_cost_usd": 24.5},
        {"event": "PREDICT", "pred_id": "pred_0156", "tag": "v17_emp_bridge_v4_1wave_es", "exploration_arm": False},
        {"event": "RESOLVE", "pred_id": "pred_0156", "tag": "v17_emp_bridge_v4_1wave_es", "succeeded": False, "confounded": False, "actual_cost_usd": 21.5},
        {"event": "PREDICT", "pred_id": "pred_0168", "tag": "v17_emp_dagger_bm2_eval", "exploration_arm": False},
        {"event": "RESOLVE", "pred_id": "pred_0168", "tag": "v17_emp_dagger_bm2_eval", "succeeded": False, "confounded": False, "actual_cost_usd": 6.0},
        {"event": "PREDICT", "pred_id": "pred_0169", "tag": "v17_dagger_head_v4_1wave_es", "exploration_arm": False},
        {"event": "RESOLVE", "pred_id": "pred_0169", "tag": "v17_dagger_head_v4_1wave_es", "succeeded": False, "confounded": True, "actual_cost_usd": 10.5, "observed_metric": "record Gen-6 pop WR 22.42% halted at cert"},
        {"event": "PREDICT", "pred_id": "pred_0171", "tag": "v17_emp_trunk_lora_v4_es", "exploration_arm": False},
    ]
    (cfg.runs_dir / "research_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8"
    )
    cfg.handoff_path.write_text("# Handoff\n\n## 1073 · 2026-12-13 21:33 UTC · supersedes 1072\n", encoding="utf-8")

    pt = sup.summarize_plateau_telemetry(cfg.runs_dir, handoff_path=cfg.handoff_path)
    assert pt["total_resolved_predictions"] == 5
    assert pt["pending_predictions"] == 1
    assert pt["predictions_since_last_success"] == 4
    assert pt["runs_since_last_promotion"] == 5  # hypothesis success alone did not promote
    assert pt["recent_confounded_streak"] == 1
    assert pt["spend_since_last_success_usd"] == 62.5
    assert pt["dominant_paradigm"] == "es"
    assert pt["active_paradigm_counts"]["es"] == 5
    assert pt["plateau_pivot_required"] is True
    assert "1073" in pt["handoff_headline"]

    prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 490.0, "total_budget_usd": 1350.0},
        plateau_telemetry=pt,
    )
    assert "ANTI-PLATEAU PIVOT RULE ACTIVE" in prompt
    assert "PLATEAU TELEMETRY:" in prompt
    assert "2-gen smoke gate" in prompt
    assert "2-consecutive-declining-gen" in prompt
    assert "decide_es_step_action" in prompt


def test_high_signal_near_miss_catcher_detects_causal_kl_miss_critic_nmixed_and_confounded(tmp_path: Path) -> None:
    """Systemic near-miss catcher flags causal-signal KL misses, critic n_mixed misses, and stranded confounds."""
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None
    now = 1_797_200_000.0

    # 1. pred_0170-style positive unconfounded causal signal that missed KL bar
    r1 = cfg.runs_dir / "arb1073_pure_critic_awr_2xa100"
    r1.mkdir()
    (r1 / "summary.json").write_text(json.dumps({
        "all_ok": True,
        "real_certified": False,
        "causal_gate": {
            "pass_causal_gate": False,
            "null_clean": True,
            "kl_real": 0.0418,
            "delta_all": 0.008294,
            "delta_mid": 0.008202,
        },
    }), encoding="utf-8")

    # 2. pred_0165-style critic that cleared quality metrics and missed only n_mixed_val_openings < 20
    r2 = cfg.runs_dir / "arb1069_emp_critic"
    r2.mkdir()
    (r2 / "summary.json").write_text(json.dumps({
        "arms": {
            "emp_value_critic_frozen": {
                "pass_critic_search_gate": False,
                "within_acc": 0.7885,
                "pooled_auroc": 0.7433,
                "n_mixed_val_openings": 13,
            }
        }
    }), encoding="utf-8")

    # 3. Predictions ledger: pred_0157 already followed up by pred_0158 vs pred_0169 still stranded!
    ledger = [
        {"event": "RESOLVE", "pred_id": "pred_0157_oom", "tag": "bptt8_oom", "succeeded": False, "confounded": True, "actual_cost_usd": 0.45, "observed_metric": "OOM"},
        {"event": "RESOLVE", "pred_id": "pred_0158_clean", "tag": "bptt8_vramguard", "succeeded": False, "confounded": False, "actual_cost_usd": 0.95, "observed_metric": "Clean rerun of pred_0157_oom failed screen"},
        {"event": "RESOLVE", "pred_id": "pred_0169_record_pop", "tag": "dagger_head_v4_es", "succeeded": False, "confounded": True, "actual_cost_usd": 10.5, "observed_metric": "record 22.42% pop WR halted at gen6 cert"},
    ]
    (cfg.runs_dir / "research_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8"
    )
    import os
    os.utime(r1 / "summary.json", (now - 120, now - 120))
    os.utime(r2 / "summary.json", (now - 300, now - 300))

    nm = sup.scan_high_signal_near_misses(cfg.runs_dir, now_ts=now)
    kinds = {x["kind"] for x in nm}
    assert "causal_signal_kl_or_cert_miss" in kinds
    assert "critic_gate_sample_count_miss" in kinds
    assert "confounded_unresolved_followup" in kinds
    conf_ids = [x["pred_id"] for x in nm if x["kind"] == "confounded_unresolved_followup"]
    assert conf_ids == ["pred_0169_record_pop"]  # pred_0157_oom excluded because pred_0158_clean followed up!

    pt = sup.summarize_plateau_telemetry(cfg.runs_dir, now_ts=now)
    prompt = sup.build_director_prompt(
        cfg, reasons=["gpu_track_finished:1"], active_waves=[], newly_finished=[],
        new_bugs=[], audit_surface=None, budget_state={}, plateau_telemetry=pt,
    )
    assert "HIGH-SIGNAL NEAR-MISSES TO FOLLOW UP" in prompt
    assert "arb1073_pure_critic_awr_2xa100" in prompt
    assert "pred_0169_record_pop" in prompt


def test_gpu_track_finished_and_queue_events_wake_director_while_cpu_es_runs(tmp_path: Path) -> None:
    """Reproduces 21:55Z idle-A100 gap: GPU completion & failed exp_queue jobs must wake Director immediately even while CPU ES runs."""
    import os
    from fc_lab_coord import claim_resource

    cfg = _make_cfg(tmp_path, enable_councils=True, min_dispatch_cooldown_sec=600.0, audit_interval_hours=24.0)
    assert cfg.runs_dir is not None and cfg.state_path is not None
    t0 = 1_797_200_000.0
    cfg.state_path.write_text(json.dumps({"last_audit_ts": t0, "last_sci_council_ts": t0, "last_dispatch_ts": t0 - 30.0}), encoding="utf-8")
    (cfg.runs_dir / "budget_state.json").write_text(json.dumps({"remaining_budget_usd": 490.0, "total_budget_usd": 1350.0}), encoding="utf-8")

    claims = cfg.runs_dir / "claims"
    es_owner = f"fc_es_policy_opt:arb1073_g04:{os.getpid()}"
    gpu_owner = "online_rl:arb1073_pure_critic_awr_real"
    assert claim_resource(claims, "civ5-rl-n2-w1b", es_owner, pid=os.getpid(), now_ts=t0, ttl_sec=600, budget_halt_path=cfg.budget_halt_lock_path)
    assert claim_resource(claims, "civ5-rl-learner", gpu_owner, pid=os.getpid(), now_ts=t0, ttl_sec=60, budget_halt_path=cfg.budget_halt_lock_path)

    # Tick 1: both CPU ES and GPU AWR active -> stays idle, records active_gpu_waves
    r1 = sup.run_cycle(cfg, now_ts=t0, provider_runner=lambda *_: (True, "unexpected"))
    assert r1["dispatched"] is False and r1["status"] == "idle_waves_running"
    assert r1["active_gpu_waves"] == [gpu_owner]

    # Tick 2 (70s later): GPU claim released/expired while CPU ES STILL runs!
    # Director MUST wake up immediately with gpu_track_finished:1 and ZERO council delay!
    prompts: List[str] = []
    councils_called: List[str] = []
    r2 = sup.run_cycle(
        cfg,
        now_ts=t0 + 70.0,
        provider_runner=lambda _p, pr, *_a: (prompts.append(pr) or True, "ok"),
        council_runner=lambda **kw: councils_called.append(kw["kind"]) or {"kind": kw["kind"]},
    )
    assert r2["dispatched"] is True
    assert "gpu_track_finished:1" in r2["reasons"]
    assert r2["finished_gpu_waves"] == [gpu_owner]
    assert councils_called == []
    assert "FINISHED GPU TRACKS (A100s NOW IDLE)" in prompts[-1]

    # Tick 3 (100s later, inside 600s cooldown): a queued final_eval fails with exit_code=5 while CPU ES runs!
    qpath = cfg.runs_dir / "exp_queue.jsonl"
    qpath.write_text(json.dumps({
        "id": "arb1072_final_eval",
        "pred_id": "pred_0169",
        "cmd": "bash runs/arb1072/final_eval.sh",
        "status": "failed",
        "exit_code": "5",
        "launched_ts": t0 + 80.0,
    }) + "\n", encoding="utf-8")
    r3 = sup.run_cycle(
        cfg,
        now_ts=t0 + 100.0,
        provider_runner=lambda _p, pr, *_a: (prompts.append(pr) or True, "ok"),
        council_runner=lambda **kw: councils_called.append(kw["kind"]) or {"kind": kw["kind"]},
    )
    assert r3["dispatched"] is True
    assert "queue_events:1" in r3["reasons"]
    assert "NEW QUEUE EVENTS (1)" in prompts[-1]
    assert "arb1072_final_eval" in prompts[-1]

    # Tick 4 (130s later): same failed job already handled -> NO duplicate dispatch!
    r4 = sup.run_cycle(cfg, now_ts=t0 + 130.0, provider_runner=lambda *_: (True, "unexpected"))
    assert r4["dispatched"] is False and r4["status"] == "idle_waves_running"


def test_run_cycle_auto_dispatches_ready_queue_job_without_false_idle_turn(tmp_path: Path) -> None:
    """When a ready exp_queue.jsonl job exists, run_cycle dispatches it immediately instead of wasting an idle LLM turn."""
    cfg = _make_cfg(tmp_path, audit_interval_hours=24.0, min_dispatch_cooldown_sec=0.0)
    assert cfg.runs_dir is not None and cfg.state_path is not None
    t0 = 1_797_200_000.0
    cfg.state_path.write_text(json.dumps({"last_audit_ts": t0}), encoding="utf-8")
    (cfg.runs_dir / "budget_state.json").write_text(json.dumps({"remaining_budget_usd": 450.0, "total_budget_usd": 1350.0}), encoding="utf-8")
    dep_rc = cfg.runs_dir / "prev.rc"
    dep_rc.write_text("0\n", encoding="utf-8")
    (cfg.runs_dir / "exp_queue.jsonl").write_text(json.dumps({
        "id": "ready_eval_job",
        "est_cost_usd": 0,
        "pred_id": "pred_0172",
        "cmd": "true",
        "depends_on": ["runs/prev.rc"],
        "status": "queued",
    }) + "\n", encoding="utf-8")

    llm_called: List[str] = []
    res = sup.run_cycle(cfg, now_ts=t0, provider_runner=lambda p, *_: (llm_called.append(p) or True, "ok"))
    assert res["dispatched"] is False
    assert res["status"] == "idle_waves_running"
    assert len(res["launched_queue_jobs"]) == 1
    assert res["launched_queue_jobs"][0]["id"] == "ready_eval_job"
    assert llm_called == []


def test_compute_method_roi_ledger_metrics_ucb_ranking_and_no_permanent_ban(tmp_path: Path) -> None:
    """Empirical Method-ROI Allocator reads research_predictions.jsonl + predictions.jsonl, computes per-family ROI/UCB,
    rewards verified gain/$ + under-explored info value, penalizes repeated high-spend duds, and never bans any family."""
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    # Primary ledger: repeated expensive ES falsifications + cheap successful Pure-Critic Tight-KL AWR + confounded ensemble
    research_preds = [
        {"event": "PREDICT", "pred_id": "p_es1", "tag": "v17_emp_trunk_lora_v4_es", "hypothesis": "isotropic ES on trunk_lora"},
        {"event": "RESOLVE", "pred_id": "p_es1", "tag": "v17_emp_trunk_lora_v4_es", "succeeded": False, "confounded": False, "actual_cost_usd": 22.0},
        {"event": "PREDICT", "pred_id": "p_es2", "tag": "v17_immortal_head_v3_es", "hypothesis": "ES head climb"},
        {"event": "RESOLVE", "pred_id": "p_es2", "tag": "v17_immortal_head_v3_es", "succeeded": False, "confounded": False, "actual_cost_usd": 24.0},
        {"event": "PREDICT", "pred_id": "p_es3", "tag": "v17_emp_bridge_v4_1wave_es", "hypothesis": "ES bridge climb"},
        {"event": "RESOLVE", "pred_id": "p_es3", "tag": "v17_emp_bridge_v4_1wave_es", "succeeded": False, "confounded": False, "actual_cost_usd": 20.0},
        {"event": "PREDICT", "pred_id": "p_es4", "tag": "v17_dagger_head_v4_1wave_es", "hypothesis": "ES dagger head"},
        {"event": "RESOLVE", "pred_id": "p_es4", "tag": "v17_dagger_head_v4_1wave_es", "succeeded": False, "confounded": False, "actual_cost_usd": 18.0},
        {"event": "PREDICT", "pred_id": "p_es5", "tag": "v17_champ_head_v3_es", "hypothesis": "ES head"},
        {"event": "RESOLVE", "pred_id": "p_es5", "tag": "v17_champ_head_v3_es", "succeeded": False, "confounded": False, "actual_cost_usd": 21.0},
        {"event": "PREDICT", "pred_id": "p_awr1", "tag": "arb1074_pure_critic_tight_kl_awr", "hypothesis": "Tight-KL AWR"},
        {"event": "RESOLVE", "pred_id": "p_awr1", "tag": "arb1074_pure_critic_tight_kl_awr", "succeeded": True, "confounded": False, "actual_cost_usd": 0.9},
        {"event": "PREDICT", "pred_id": "p_awr2", "tag": "arb1075_pure_critic_awr_rep", "hypothesis": "Tight-KL AWR replicate"},
        {"event": "RESOLVE", "pred_id": "p_awr2", "tag": "arb1075_pure_critic_awr_rep", "succeeded": True, "confounded": False, "actual_cost_usd": 1.1},
        {"event": "PREDICT", "pred_id": "p_ens1", "tag": "qd_diverse_ensemble_v1", "hypothesis": "QD ensemble"},
        {"event": "RESOLVE", "pred_id": "p_ens1", "tag": "qd_diverse_ensemble_v1", "succeeded": False, "confounded": True, "actual_cost_usd": 2.0},
    ]
    (runs / "research_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in research_preds) + "\n", encoding="utf-8"
    )

    # Secondary ledger (`runs/predictions.jsonl`): adds critic_search & distill_dagger entries
    extra_preds = [
        {"event": "RESOLVE", "pred_id": "p_crit1", "tag": "arb1069_emp_value_critic_search", "succeeded": True, "confounded": False, "actual_cost_usd": 1.5},
        {"event": "RESOLVE", "pred_id": "p_dag1", "tag": "v17_emp_dagger_bm2_eval", "succeeded": False, "confounded": False, "actual_cost_usd": 6.0},
    ]
    (runs / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in extra_preds) + "\n", encoding="utf-8"
    )

    roi = sup.compute_method_roi_ledger(runs)
    assert roi["total_resolved"] == 10
    assert roi["total_spend_usd"] == 116.5

    expected_families = {
        "es", "guided_es", "rl_ppo_awr", "ensemble",
        "critic_search", "causal_triage", "distill_dagger", "deity_curriculum",
    }
    assert set(roi["families"].keys()) == expected_families

    fams = roi["families"]
    # Exact per-family accounting
    assert fams["es"]["n_runs"] == 5
    assert fams["es"]["n_succeeded"] == 0
    assert fams["es"]["n_falsified"] == 5
    assert fams["es"]["n_confounded"] == 0
    assert fams["es"]["total_spend_usd"] == 105.0
    assert fams["es"]["avg_cost_usd"] == 21.0
    assert fams["es"]["success_rate"] == 0.0
    assert fams["es"]["status_hint"] == "diminishing_returns_retire_failed_configs"

    assert fams["rl_ppo_awr"]["n_runs"] == 2
    assert fams["rl_ppo_awr"]["n_succeeded"] == 2
    assert fams["rl_ppo_awr"]["n_falsified"] == 0
    assert fams["rl_ppo_awr"]["success_rate"] == 1.0
    assert fams["rl_ppo_awr"]["avg_cost_usd"] == 1.0
    assert fams["rl_ppo_awr"]["status_hint"] == "high_roi"

    assert fams["ensemble"]["n_runs"] == 1
    assert fams["ensemble"]["n_confounded"] == 1
    assert fams["ensemble"]["n_falsified"] == 0
    assert fams["ensemble"]["status_hint"] == "unexplored"

    assert fams["guided_es"]["n_runs"] == 0
    assert fams["causal_triage"]["n_runs"] == 0
    assert fams["deity_curriculum"]["n_runs"] == 0

    # Ranking invariants:
    # 1. Verified cheap high-ROI (rl_ppo_awr) beats repeated high-spend dud (es)
    assert fams["rl_ppo_awr"]["ucb_priority_score"] > fams["es"]["ucb_priority_score"]
    # 2. Under-explored high-leverage families (guided_es, causal_triage) beat repeated high-spend dud (es)
    assert fams["guided_es"]["ucb_priority_score"] > fams["es"]["ucb_priority_score"]
    assert fams["causal_triage"]["ucb_priority_score"] > fams["es"]["ucb_priority_score"]
    # 3. Confounded-only ensemble is NOT penalized like clean-falsified duds
    assert fams["ensemble"]["ucb_priority_score"] > fams["es"]["ucb_priority_score"]
    # 4. NEVER permanently bans any family (positive floor >= 0.05)
    assert all(f["ucb_priority_score"] >= 0.05 for f in fams.values())
    assert roi["ranked_families"][0] == "rl_ppo_awr"
    assert roi["ranked_families"][-1] == "es"


def test_director_and_council_prompts_inject_method_roi_hyperband_and_causal_triage(tmp_path: Path) -> None:
    """Both Director prompt and Scientific Research Council prompts inject Empirical Method-ROI,
    Hyperband Rungs 0->1->2->3, Retire-Config-Not-Family Rule, and Plateau Causal Triage gate."""
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None and cfg.registry_db is not None
    mem.init_db(cfg.registry_db)
    (cfg.runs_dir / "research_predictions.jsonl").write_text(
        json.dumps({"event": "RESOLVE", "pred_id": "p1", "tag": "v17_emp_trunk_lora_v4_es", "succeeded": False, "confounded": False, "actual_cost_usd": 20.0}) + "\n"
        + json.dumps({"event": "RESOLVE", "pred_id": "p2", "tag": "arb1074_pure_critic_tight_kl_awr", "succeeded": True, "confounded": False, "actual_cost_usd": 0.9}) + "\n",
        encoding="utf-8",
    )

    roi = sup.compute_method_roi_ledger(cfg.runs_dir)
    pt = {
        "plateau_pivot_required": True,
        "runs_since_last_promotion": 6,
        "predictions_since_last_success": 4,
        "recent_falsified_streak": 4,
        "recent_confounded_streak": 0,
        "spend_since_last_success_usd": 80.0,
        "dominant_paradigm": "es",
        "dominant_paradigm_share": 0.75,
    }
    dir_prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 690.0, "total_budget_usd": 1550.0, "reserve_floor_usd": 20.0},
        plateau_telemetry=pt,
        method_roi_ledger=roi,
    )
    for required_tok in (
        "EMPIRICAL METHOD-ROI ALLOCATOR & HYPERBAND RUNG PROTOCOL",
        "Rung 0 ($0 shard screen / causal loss triage)",
        "Rung 1 ($0.45 GPU or 180-360g smoke)",
        "Rung 2 (720-1080g paired confirm w/ anytime-valid futility stop)",
        "Rung 3 (2,160g+ promotion w/ multiple-testing audit)",
        "RETIRE-CONFIG-NOT-FAMILY RULE",
        "Guided ES",
        "Pure-Critic Tight-KL AWR",
        "fc_causal_loss_triage.py",
        "MANDATORY PLATEAU CAUSAL TRIAGE GATE",
        "guided_es",
        "rl_ppo_awr",
        "1550",
        "$20 hard floor",
    ):
        assert required_tok in dir_prompt, f"Missing {required_tok!r} in Director prompt"

    # Now verify Scientific Research Council injects the exact same protocol into BOTH Stage-1 seats
    seen_stage1: List[str] = []

    def fake_council_agent(provider: str, prompt: str, _cwd: Path, _timeout: int) -> Tuple[bool, str, str]:
        if "Stage-1 Seat" in prompt:
            seen_stage1.append(prompt)
        return True, provider, "COUNCIL_OK"

    dossier = council.run_two_stage_council(
        kind="scientific_research",
        repo_dir=tmp_path,
        runs_dir=cfg.runs_dir,
        registry_db=cfg.registry_db,
        cycle_idx=0,
        context_summary=f"plateau_telemetry={json.dumps(pt, sort_keys=True)}",
        agent_runner=fake_council_agent,
    )
    assert len(seen_stage1) == 2
    assert "method_roi_ledger" in dossier
    assert dossier["method_roi_ledger"]["families"]["rl_ppo_awr"]["n_succeeded"] == 1
    for idx, sp in enumerate(seen_stage1):
        for required_tok in (
            "EMPIRICAL METHOD-ROI ALLOCATOR & HYPERBAND RUNG PROTOCOL",
            "Rung 0 ($0 shard screen / causal loss triage)",
            "Rung 2 (720-1080g paired confirm w/ anytime-valid futility stop)",
            "RETIRE-CONFIG-NOT-FAMILY RULE",
            "fc_causal_loss_triage.py",
            "MANDATORY PLATEAU CAUSAL TRIAGE GATE",
        ):
            assert required_tok in sp, f"Missing {required_tok!r} in Council Stage-1 Seat {idx + 1}"


def test_scientific_council_injects_v17_engine_reality_and_meta_audit_into_both_seats(tmp_path: Path) -> None:
    """Both Stage-1 seats of the Scientific Research Council (especially Seat 2 Critic) MUST receive
    the compiled v17 Engine Reality Truth Table and Mandatory Lab Self-Audit Checklist."""
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    db = runs / "scientific_registry.db"
    mem.init_db(db)

    # Direct truth-table & helper contract checks
    blk_default = council.format_engine_reality_and_meta_audit_block()
    blk_critic = council.format_engine_reality_and_meta_audit_block(is_critic_seat=True)
    assert "SEAT-2 CRITIC ENFORCEMENT" not in blk_default
    assert "SEAT-2 CRITIC ENFORCEMENT" in blk_critic

    required_v17_tokens = (
        "ENGINE REALITY & LAB META-AUDIT LENS",
        "CIV5_FC_PLAN_BIAS",
        "buy_defender",
        "reposition_units",
        "buy_and_reposition",
        "CIV5_FC_PLAN_SUB_MASK != 0xFFFFFFFF",
        "CIV5_FC_MACRO_EPS",
        "SUB 12",
        "SUB 10",
        "SUB 13",
        "GetTourism()",
        "CivFullControlDiplo.h:2452-2459",
        "> 2*iGain",
        "MANDATORY LAB SELF-AUDIT CHECKLIST",
        "reward-hacking",
        "gradient",
        "win_modes",
        "dows_init",
        "cities_captured",
    )
    for tok in required_v17_tokens:
        assert tok in council.V17_ENGINE_CAPABILITY_TRUTH_TABLE or tok in blk_default, f"Missing {tok!r} in truth table"
        assert tok in blk_critic, f"Missing {tok!r} in critic lens block"

    # End-to-end Scientific Research Council injection into BOTH Stage-1 seats
    stage1_by_seat: List[str] = []

    def fake_runner(provider: str, prompt: str, _cwd: Path, _timeout: int) -> Tuple[bool, str, str]:
        if "Stage-1 Seat" in prompt:
            stage1_by_seat.append(prompt)
        return True, provider, "AUDIT_OK"

    council.run_two_stage_council(
        kind="scientific_research",
        repo_dir=tmp_path,
        runs_dir=runs,
        registry_db=db,
        cycle_idx=0,
        context_summary="test engine reality lens",
        agent_runner=fake_runner,
    )
    assert len(stage1_by_seat) == 2
    seat1_prompt = next(p for p in stage1_by_seat if "Stage-1 Seat 1" in p)
    seat2_prompt = next(p for p in stage1_by_seat if "Stage-1 Seat 2" in p)

    for tok in required_v17_tokens:
        assert tok in seat1_prompt, f"Missing {tok!r} in Scientific Council Seat 1"
        assert tok in seat2_prompt, f"Missing {tok!r} in Scientific Council Seat 2"
    assert "SEAT-2 CRITIC ENFORCEMENT" in seat2_prompt
    assert "SEAT-2 CRITIC ENFORCEMENT" not in seat1_prompt


def test_online_starvation_alarm_and_council_self_heal(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None and cfg.registry_db is not None
    mem.init_db(cfg.registry_db)
    pred_path = cfg.runs_dir / "research_predictions.jsonl"

    # 8 offline/ensemble failed predictions -> online_opt_share == 0.0 -> MUST trigger online_starvation_alarm!
    rows = []
    offline_tags = [
        "arb1142_surgical_cf_distill",
        "arb1143_static_ensemble_moe",
        "arb1144_surgical_ss_conv",
        "arb1145_surgical_early_def",
        "arb1146_surgical_purch_calib",
        "arb1147_kickstart_king_screen",
        "arb1148_t80_specialist_select",
        "arb1150_offline_pref_diag",
    ]
    for i, tag in enumerate(offline_tags, start=1):
        pid = f"pred_{i:04d}"
        rows.append(json.dumps({"event": "PREDICT", "pred_id": pid, "tag": tag, "hypothesis": "offline kl sweep"}))
        rows.append(json.dumps({"event": "RESOLVE", "pred_id": pid, "tag": tag, "succeeded": False, "confounded": False, "actual_cost_usd": 1.0}))
    pred_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    pt = sup.summarize_plateau_telemetry(cfg.runs_dir, progress_awareness={"consecutive_no_promote": 6})
    assert pt["recent_online_opt_share"] == 0.0
    assert pt["recent_offline_or_ensemble_share"] == 1.0
    assert pt["online_starvation_alarm"] is True
    assert pt["plateau_pivot_required"] is True

    # Council quota marker catches rc=0 quota text and surfaces P0 COUNCIL SELF-HEAL ALERT in prompt
    assert council._text_looks_like_provider_error("You've hit your Fable limit · resets 8pm (UTC).") is not None
    assert council._text_looks_like_provider_error("Concrete Stage-1 scientific report with findings.") is None

    def failing_council_runner(provider: str, _prompt: str, _cwd: Path, _to: int) -> Tuple[bool, str, str]:
        if provider == "claude":
            return False, "claude", "COUNCIL_AGENT_FAILED: provider_error:claude:hit your"
        return True, provider, "OK_REPORT"

    dossier = council.run_two_stage_council(
        kind="scientific_research",
        repo_dir=tmp_path,
        runs_dir=cfg.runs_dir,
        registry_db=cfg.registry_db,
        cycle_idx=0,
        context_summary="test degraded council",
        agent_runner=failing_council_runner,
    )
    assert dossier["council_health"]["degraded"] is True
    assert dossier["council_health"]["seats_ok"] == 1

    prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 463.92},
        council_dossiers=[dossier],
        plateau_telemetry=pt,
    )
    assert "HARD ONLINE-EXPLORATION STARVATION ALARM" in prompt
    assert "P0 COUNCIL SELF-HEAL ALERT" in prompt

    # Adding 2 online ES/search predictions lifts online_opt_share >= 0.20 and clears alarm
    rows.append(json.dumps({"event": "PREDICT", "pred_id": "pred_0009", "tag": "arb1152_guided_es_trunk_lora", "hypothesis": "online guided es"}))
    rows.append(json.dumps({"event": "PREDICT", "pred_id": "pred_0010", "tag": "arb1153_receding_fow_tactsearch", "hypothesis": "online search ei"}))
    pred_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    pt2 = sup.summarize_plateau_telemetry(cfg.runs_dir, progress_awareness={"consecutive_no_promote": 6})
    assert pt2["recent_online_opt_share"] == 0.2
    assert pt2["online_starvation_alarm"] is False


def test_dev_deity_staleness_tracker_detects_15_exp_gap_and_resets(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.registry_db is not None
    mem.init_db(cfg.registry_db)

    # Fewer than 15 experiments in DB -> dev_deity_stale must remain False
    for i in range(10):
        mem.record_experiment(
            tag=f"emp_exp_{i}",
            win_rate_pct=18.0,
            verdict="NO-PROMOTE",
            config={"difficulty": "emperor", "total_games": 100},
            db_path=cfg.registry_db,
        )
    pa_early = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa_early["exps_since_dev_deity"] == 10
    assert pa_early["dev_deity_stale"] is False

    # Reaching 15 non-Deity experiments trips dev_deity_stale=True
    for i in range(5):
        mem.record_experiment(
            tag=f"imm_exp_{i}",
            win_rate_pct=12.0,
            verdict="NO-PROMOTE",
            config={"difficulty": "immortal", "total_games": 100},
            db_path=cfg.registry_db,
        )
    pa_stale = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa_stale["exps_since_dev_deity"] == 15
    assert pa_stale["dev_deity_stale"] is True

    # Logging a Dev-Deity experiment resets the staleness counter cleanly
    mem.record_experiment(
        tag="arb1201_dev_deity_check",
        win_rate_pct=4.0,
        verdict="TESTED",
        config={"difficulty": "deity", "total_games": 36},
        db_path=cfg.registry_db,
    )
    pa_fresh = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa_fresh["exps_since_dev_deity"] == 0
    assert pa_fresh["dev_deity_stale"] is False
    assert pa_fresh["last_dev_deity_tag"] == "arb1201_dev_deity_check"

    # 15 more non-Deity experiments re-triggers dev_deity_stale=True
    for i in range(15):
        mem.record_experiment(
            tag=f"post_deity_emp_{i}",
            win_rate_pct=19.0,
            verdict="NO-PROMOTE",
            config={"difficulty": "emperor", "total_games": 100},
            db_path=cfg.registry_db,
        )
    pa_stale2 = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert pa_stale2["exps_since_dev_deity"] == 15
    assert pa_stale2["dev_deity_stale"] is True
    assert pa_stale2["last_dev_deity_tag"] == "arb1201_dev_deity_check"


def test_lab_efficiency_telemetry_bundling_and_anti_hype_prompt_injection(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None

    # 2 queued serial single-arm evals + 1 bundled multi-challenger eval + 1 completed eval
    queue_rows = [
        {
            "id": "eval_arm_a",
            "pred_id": "pred_a",
            "status": "queued",
            "cmd": "python3 scripts/fc_eval_fleet.py --checkpoint a.cvfc --champion base.cvfc --keep-warm-sec 240",
        },
        {
            "id": "eval_arm_b",
            "pred_id": "pred_b",
            "status": "pending",
            "cmd": "python3 scripts/fc_eval_fleet.py --checkpoint b.cvfc --champion base.cvfc",
        },
        {
            "id": "eval_bundled_ok",
            "pred_id": "pred_c",
            "status": "queued",
            "cmd": "python3 scripts/fc_eval_fleet.py --challengers a.cvfc,b.cvfc --champion base.cvfc",
        },
        {
            "id": "eval_done",
            "pred_id": "pred_d",
            "status": "completed",
            "cmd": "python3 scripts/fc_eval_fleet.py --checkpoint d.cvfc --champion base.cvfc",
        },
    ]
    (cfg.runs_dir / "exp_queue.jsonl").write_text(
        "\n".join(json.dumps(r) for r in queue_rows) + "\n", encoding="utf-8"
    )
    (cfg.runs_dir / "research_predictions.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "PREDICT", "pred_id": "p1", "tag": "t1"}),
            json.dumps({"event": "RESOLVE", "pred_id": "p1", "tag": "t1", "succeeded": False, "actual_cost_usd": 10.0}),
            json.dumps({"event": "PREDICT", "pred_id": "p2", "tag": "t2"}),
            json.dumps({"event": "RESOLVE", "pred_id": "p2", "tag": "t2", "succeeded": False, "actual_cost_usd": 15.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    eval_dir = cfg.runs_dir / "eval_sample"
    eval_dir.mkdir(parents=True)
    (eval_dir / "eval_summary.json").write_text(json.dumps({"wall_s": 120.0}), encoding="utf-8")

    le = sup.summarize_lab_efficiency_telemetry(cfg.runs_dir, {"effective_spend_usd": 40.0})
    assert le["queued_serial_eval_count"] == 2
    assert le["queued_serial_eval_ids"] == ["eval_arm_a", "eval_arm_b"]
    assert le["redundant_baseline_bundle_recommended"] is True
    assert le["estimated_bundle_savings_usd"] == 14.0
    assert le["logged_prediction_cost_usd"] == 25.0
    assert le["cost_drift_usd"] == 15.0
    assert le["avg_eval_wall_s"] == 120.0
    assert le["warm_vm_jobs_recent"] == 1

    prompt = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=None,
        budget_state={"remaining_budget_usd": 420.0, "effective_spend_usd": 40.0},
        progress_awareness={"stagnation_alarm": False, "exps_since_dev_deity": 16, "dev_deity_stale": True},
        lab_efficiency=le,
    )
    assert "!!! SELF-OPTIMIZING EFFICIENCY & BUNDLING MONITOR !!!" in prompt
    assert "shared-baseline" in prompt
    assert "DEV-DEITY CADENCE STALE" in prompt
    assert "Emperor+Immortal" in prompt
    assert "36-seed King Dev Panel" not in prompt
    assert "Anti-Hype Rule" in prompt
    assert "$20 hard floor" in prompt
    assert "PRIMARY OPERATIONAL METRIC" in prompt
    assert "p < 0.05" in prompt
    assert "n >= 100" in prompt


def test_fc_eval_mcnemar_promotion_gate_and_enemy_capitals_captured(tmp_path: Path) -> None:
    import fc_eval  # noqa: PLC0415

    # 1. Verify post-game enemy_capitals_captured extraction from events.csv
    ev_csv = tmp_path / "events.csv"
    ev_csv.write_text(
        "turn,type,a,b,detail\n"
        "120,city_captured,0,2,city=Paris capital=1 orig_cap=1 orig_owner=2\n"
        "135,city_captured,0,2,city=Washington capital=1 orig_cap=1 orig_owner=0 recapture=1\n"
        "150,city_captured,0,2,city=Lyon capital=0 orig_owner=2\n"
        "165,city_captured,1,3,city=Berlin capital=1 orig_cap=1 orig_owner=3\n",
        encoding="utf-8",
    )
    parsed = fc_eval.parse_events_csv(ev_csv, seat=0)
    assert parsed["cities_captured"] == 3
    assert parsed["enemy_capitals_captured"] == 1

    # 2. Verify evaluate_promotion_gate records mcnemar_p and rejects borderline p >= 0.05 (5-0 -> p=0.0625)
    def _row(seed: int, won: bool) -> dict:
        return {
            "difficulty": "king",
            "seed": seed,
            "seat": 0,
            "rc": 0,
            "cp_leak": 0,
            "missing_audit": False,
            "neural_ownership_pct": 100,
            "unhandled": 0,
            "summary_valid": True,
            "official_ended": True,
            "official_win": won,
            "non_time_win": won,
            "bankrupt_turns": 10,
            "map": "Pangaea",
            "engine_hash": "eng",
            "db_hash": "db",
            "lua_hash": "lua",
            "major_civs": {"0": "A", "1": "B"},
            "major_leaders": {"0": "X", "1": "Y"},
            "seat_civ": "A",
            "seat_leader": "X",
        }

    champ = [_row(1000 + i, False) for i in range(36)]
    chall_5_0 = [_row(1000 + i, i < 5) for i in range(36)]
    gate_borderline = fc_eval.evaluate_promotion_gate(
        chall_5_0, champ, target_difficulty="king", n_boot=500, rng_seed=42
    )
    assert gate_borderline["mcnemar_p"] == 0.0625
    assert gate_borderline["checks"]["mcnemar_p"] == 0.0625
    assert gate_borderline["checks"]["mcnemar_p_met"] is False
    assert gate_borderline["verdict"] == "NO-PROMOTE"
    assert any("MCNEMAR_P_NOT_SIGNIFICANT" in r for r in gate_borderline["reasons"])

    # 6-0 discordant flips -> exact two-sided McNemar p = 0.03125 < 0.05 -> PROMOTE
    chall_6_0 = [_row(1000 + i, i < 6) for i in range(36)]
    gate_sig = fc_eval.evaluate_promotion_gate(
        chall_6_0, champ, target_difficulty="king", n_boot=500, rng_seed=42
    )
    assert gate_sig["mcnemar_p"] == 0.03125
    assert gate_sig["checks"]["mcnemar_p_met"] is True
    assert gate_sig["verdict"] == "PROMOTE"


def test_arb11xx_paradigm_classifier_active_wave_suppression_compact_prompt_and_council_cadence(tmp_path: Path) -> None:
    """Verify arb11xx tags classify out of 'other', active online waves suppress false starvation alarm,
    Director prompt stays well under 12k chars, and finished waves inside sci-council interval skip slow LLM council."""
    # (a) Classifier coverage across arb11xx naming patterns
    expected = {
        "arb1153_guided_trunk_lora_es": "guided_es",
        "arb1158_reseed_exit": "critic_search",
        "arb1156_receding_portfolio_v2": "critic_search",
        "arb1142_surgical_cf_distill": "distill_dagger",
        "arb1147_kickstart_king_screen": "distill_dagger",
        "arb1160_ens4_moe_router": "ensemble",
        "arb1161_option_preference_v1": "rl_ppo_awr",
        "arb1162_cppo_emperor": "rl_ppo_awr",
        "arb1164_es_trunk_lora": "es",
    }
    for tag, fam in expected.items():
        assert sup._classify_prediction_paradigm(tag) == fam, f"paradigm mismatch for {tag}"
        assert council.classify_method_family(tag) == fam, f"method family mismatch for {tag}"
    assert sup._is_online_optimization_prediction("arb1153_guided_trunk_lora_es") is True
    assert sup._is_online_optimization_prediction("arb1158_reseed_exit") is True

    # (b) Active online wave suppresses false online_starvation_alarm
    cfg = _make_cfg(tmp_path)
    assert cfg.runs_dir is not None
    rows = []
    for i in range(1, 7):
        pid = f"pred_{i:04d}"
        tag = f"arb114{i}_surgical_offline_sweep"
        rows.append(json.dumps({"event": "PREDICT", "pred_id": pid, "tag": tag, "hypothesis": "offline kl"}))
        rows.append(json.dumps({"event": "RESOLVE", "pred_id": pid, "tag": tag, "succeeded": False, "confounded": False, "actual_cost_usd": 1.0}))
    (cfg.runs_dir / "research_predictions.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    pt_no_wave = sup.summarize_plateau_telemetry(cfg.runs_dir, progress_awareness={"consecutive_no_promote": 6})
    assert pt_no_wave["online_starvation_alarm"] is True

    pt_active_es = sup.summarize_plateau_telemetry(
        cfg.runs_dir,
        progress_awareness={"consecutive_no_promote": 6},
        active_waves=[{"lineage_id": "fc_es_policy_opt:arb1153_guided_trunk_lora_es:999", "status": "claimed"}],
    )
    assert pt_active_es["active_online_wave"] is True
    assert pt_active_es["online_starvation_alarm"] is False

    pt_active_exit = sup.summarize_plateau_telemetry(
        cfg.runs_dir,
        progress_awareness={"consecutive_no_promote": 6},
        active_waves=[{"lineage_id": "fc_p0ceil:arb1158_reseed_exit", "status": "claimed"}],
    )
    assert pt_active_exit["active_online_wave"] is True
    assert pt_active_exit["online_starvation_alarm"] is False

    pt_non_online = sup.summarize_plateau_telemetry(
        cfg.runs_dir,
        progress_awareness={"consecutive_no_promote": 6},
        active_waves=[{"lineage_id": "eval_panel_only", "status": "claimed"}],
    )
    assert pt_non_online["active_online_wave"] is False
    assert pt_non_online["online_starvation_alarm"] is True

    # (c) Compact Director prompt stays well under 12,000 chars even with all alarms active
    pa_all = {
        "stagnation_alarm": True,
        "consecutive_no_promote": 10,
        "best_recent_wr_pct": 15.5,
        "consecutive_flat_waves": 5,
        "exps_since_dev_deity": 16,
        "dev_deity_stale": True,
    }
    le_all = {
        "queued_serial_eval_count": 2,
        "queued_serial_eval_ids": ["a", "b"],
        "redundant_baseline_bundle_recommended": True,
        "estimated_bundle_savings_usd": 14.0,
        "cost_drift_usd": 15.0,
        "cost_drift_pct": 3.0,
        "avg_eval_wall_s": 120.0,
    }
    prompt_all = sup.build_director_prompt(
        cfg,
        reasons=["fleet_idle_no_active_wave"],
        active_waves=[],
        newly_finished=[],
        new_bugs=[],
        audit_surface=sup.ROTATING_AUDIT_SURFACES[0],
        budget_state={"remaining_budget_usd": 450.0, "total_budget_usd": 1550.0, "reserve_floor_usd": 20.0},
        progress_awareness=pa_all,
        plateau_telemetry=pt_no_wave,
        lab_efficiency=le_all,
        council_dossiers=[{"kind": "scientific_research", "council_health": {"degraded": True, "seats_ok": 1}}],
    )
    assert len(prompt_all) < 12000, f"Prompt too large: {len(prompt_all)} chars"
    assert "are CLOSED" not in prompt_all
    assert "ONCE per new champion" in prompt_all
    assert "under 150 lines" in prompt_all

    # (d) Council cadence defaults (4h audit / 2h sci council) & finished wave inside sci interval skips slow LLM council
    default_cfg = sup.DirectorConfig(repo_dir=tmp_path)
    assert default_cfg.audit_interval_hours == 4.0
    assert default_cfg.scientific_council_interval_sec == 7200.0

    cfg_c = _make_cfg(tmp_path, enable_councils=True, min_dispatch_cooldown_sec=0.0)
    t0 = 1_798_000_000.0
    assert cfg_c.state_path is not None
    cfg_c.state_path.write_text(json.dumps({"last_audit_ts": t0, "last_sci_council_ts": t0}), encoding="utf-8")
    fin_dir = cfg_c.runs_dir / "online_rl" / "wave_fast"
    fin_dir.mkdir(parents=True)
    (fin_dir / "manifest.json").write_text(json.dumps({"lineage_id": "wave_fast", "status": "completed", "iteration": 2}), encoding="utf-8")
    import os
    os.utime(fin_dir / "manifest.json", (t0 + 60, t0 + 60))

    councils_called: List[str] = []
    res = sup.run_cycle(
        cfg_c,
        now_ts=t0 + 300.0,
        provider_runner=lambda *_a: (True, "ok"),
        council_runner=lambda **kw: councils_called.append(kw["kind"]) or {"kind": kw["kind"]},
    )
    assert res["dispatched"] is True
    assert councils_called == []


def test_unlocked_reserve_floor_and_async_council_nonblocking(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_cfg(tmp_path, enable_councils=True, async_councils=True, min_dispatch_cooldown_sec=0.0)
    assert cfg.runs_dir is not None and cfg.budget_halt_lock_path is not None

    # Queue dispatches cleanly at remaining=$150 (above $20 floor) and blocks at remaining=$19
    qpath = cfg.runs_dir / "exp_queue.jsonl"
    qpath.write_text(
        json.dumps({"id": "q_low", "est_cost_usd": 0, "pred_id": "p1", "cmd": "echo hi", "status": "queued"}) + "\n",
        encoding="utf-8",
    )
    blocked = sup.dispatch_ready_queue_jobs(
        cfg.runs_dir,
        tmp_path,
        {"remaining_budget_usd": 19.0},
        budget_halt_lock_path=cfg.budget_halt_lock_path,
        spawner=lambda *_a: 12345,
    )
    assert blocked == []
    launched = sup.dispatch_ready_queue_jobs(
        cfg.runs_dir,
        tmp_path,
        {"remaining_budget_usd": 150.0},
        budget_halt_lock_path=cfg.budget_halt_lock_path,
        spawner=lambda *_a: 12345,
    )
    assert len(launched) == 1 and launched[0]["id"] == "q_low"

    # Async council reads already-completed report in <1ms without blocking and does not spawn on healthy routine turn
    cdir = cfg.runs_dir / "council_reports"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "1797300000_scientific_research.json").write_text(
        json.dumps({"kind": "scientific_research", "surface": "next", "seats": [], "stage2_cross_exam": {"S": "ASYNC_NOTE"}}),
        encoding="utf-8",
    )
    spawned: List[str] = []
    monkeypatch.setattr(sup, "_spawn_async_council", lambda **kw: spawned.append(kw["kind"]) or 9999)
    seen_prompts: List[str] = []
    res = sup.run_cycle(
        cfg,
        now_ts=1_797_300_100.0,
        provider_runner=lambda _p, pr, *_a: (seen_prompts.append(pr) or True, "ok"),
    )
    assert res["dispatched"] is True
    assert "ASYNC_NOTE" in seen_prompts[0]
    assert "PRIMARY OPERATIONAL METRIC" in seen_prompts[0]
    assert spawned == []  # Healthy routine turn: zero background council spawned


def test_council_readonly_cmd_self_heal_and_error_trace(tmp_path: Path, monkeypatch) -> None:
    # Verify CLI flags that prevent Stage-1 max-turns and high-effort timeout failures
    monkeypatch.setattr(council.shutil, "which", lambda name: f"/usr/bin/{name}")
    c_cmd = council._resolve_readonly_cmd("claude", "audit", timeout_sec=120)
    assert c_cmd is not None and "--max-turns" in c_cmd
    assert int(c_cmd[c_cmd.index("--max-turns") + 1]) >= 24
    cs_cmd = council._resolve_readonly_cmd("claude:sonnet", "audit", timeout_sec=120)
    assert cs_cmd is not None and "--max-turns" in cs_cmd
    assert int(cs_cmd[cs_cmd.index("--max-turns") + 1]) >= 24
    x_cmd = council._resolve_readonly_cmd("codex", "audit", timeout_sec=120)
    assert x_cmd is not None and 'model_reasoning_effort="medium"' in x_cmd
    a_cmd = council._resolve_readonly_cmd("agy", "audit", timeout_sec=120)
    assert a_cmd is not None and "--mode" in a_cmd and "plan" in a_cmd and "--effort" in a_cmd

    # Verify fallback error trace preserves EVERY failed provider reason (not only the last one)
    class _FakeProc:
        def __init__(self, rc: int, out: str, err: str) -> None:
            self.returncode = rc
            self._out = out
            self._err = err
            self.pid = 99999

        def communicate(self, timeout=None):
            return self._out, self._err

    def _fake_popen(cmd, **_kw):
        if "codex" in cmd[0]:
            return _FakeProc(1, "", "codex_fail_reason")
        if "agy" in cmd[0]:
            return _FakeProc(1, "", "agy_fail_reason")
        return _FakeProc(1, "", "claude_fail_reason")

    monkeypatch.setattr(council.subprocess, "Popen", _fake_popen)
    ok, used, msg = council.default_council_agent_runner("codex", "audit", tmp_path, timeout_sec=60)
    assert ok is False and used == "codex"
    assert "codex_fail_reason" in msg and "agy_fail_reason" in msg and "claude_fail_reason" in msg


def test_anti_plateau_basin_retirement_leap_quota_o2_breaker_and_discounted_ucb(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    halt = runs / "BUDGET_HALT.lock"

    # 1. Record 6 non-promoted runs in the same 2.19M tight_awr_perm v17 Science basin,
    #    including 1 offline proxy pass (must NOT reset the basin retirement counter!)
    #    and 2 consecutive high-proxy live flops (must trip O2 Goodhart circuit breaker!).
    preds_lines: List[str] = []
    for i in range(1, 7):
        pid = f"pred_09{i:02d}"
        if i == 3:
            tag = "arb1257_fulltrunk_tightkl_cppo_offline_causal"
            hyp = "Offline holdout causal_gate check"
            obs = "offline holdout causal_gate passed 42.3x (screen only)"
            succ = True
        elif i in (5, 6):
            tag = f"arb126{i}_cppo_proxy_live_screen"
            hyp = "High offline causal_gate proxy transfer to 108p live screen"
            obs = "108 pairs Emperor 11/36 (-5.6pp) Immortal 3/36 (-13.9pp) FALSIFIED"
            succ = False
        else:
            tag = f"arb125{i}_tight_awr_es_tweak"
            hyp = "Fine-tune tight_awr_perm on v17"
            obs = "108 pairs Emperor 10/36 Immortal 4/36 NO-PROMOTE"
            succ = False
        preds_lines.append(json.dumps({
            "event": "PREDICT", "pred_id": pid, "tag": tag, "hypothesis": hyp, "est_cost_usd": 4.0,
        }))
        preds_lines.append(json.dumps({
            "event": "RESOLVE", "pred_id": pid, "tag": tag, "succeeded": succ,
            "confounded": False, "actual_cost_usd": 4.0, "observed_metric": obs,
        }))
    (runs / "research_predictions.jsonl").write_text("\n".join(preds_lines) + "\n", encoding="utf-8")

    # Also drop a recent offline causal near-miss summary.json — must be suppressed while quarantined!
    nm_dir = runs / "arb1299_offline_causal_miss"
    nm_dir.mkdir(parents=True)
    (nm_dir / "summary.json").write_text(json.dumps({
        "causal_gate": {"null_clean": True, "delta_all": 0.015, "delta_mid": 0.020, "pass_causal_gate": False, "kl_real": 0.03},
        "real_certified": False,
    }), encoding="utf-8")

    bl = sup.compute_basin_ledger(runs)
    assert "2.19m_d128:tight_awr_perm:v17:science" in bl["retired_basins"]

    o2 = sup.compute_o2_proxy_circuit_breaker(runs)
    assert o2["proxy_quarantined"] is True
    assert o2["consecutive_proxy_flops"] >= 2

    # Offline causal near-miss MUST be suppressed when O2 proxy breaker is quarantined!
    near_misses = sup.scan_high_signal_near_misses(runs)
    assert not any(nm.get("kind") == "causal_signal_kl_or_cert_miss" for nm in near_misses)

    # Plateau telemetry must track spend_since_last_live_promote_usd across offline proxy passes
    pt = sup.summarize_plateau_telemetry(runs)
    assert pt["plateau_pivot_required"] is True
    assert pt["proxy_quarantined"] is True
    assert pt["predictions_since_last_live_promote"] == 6
    assert pt["spend_since_last_live_promote_usd"] == 24.0

    # 2. Queue an EXPLOIT job on the retired basin AND a LEAP job on a new structural island:
    #    EXPLOIT must be HARD-BLOCKED (`blocked_basin_retired`); LEAP must launch cleanly!
    qpath = runs / "exp_queue.jsonl"
    qjobs = [
        {
            "id": "arb1300_another_tight_tweak",
            "pred_id": "pred_1300",
            "tier": "EXPLOIT",
            "cmd": "python3 scripts/fc_es_policy_opt.py",
            "est_cost_usd": 3.5,
            "status": "queued",
        },
        {
            "id": "arb1301_bm1_prewar_critic_router",
            "pred_id": "pred_1301",
            "tier": "LEAP",
            "cmd": "python3 scripts/fc_eval_fleet.py --prewar-router",
            "est_cost_usd": 6.0,
            "status": "queued",
        },
    ]
    qpath.write_text("\n".join(json.dumps(j) for j in qjobs) + "\n", encoding="utf-8")
    spawned: List[str] = []
    launched = sup.dispatch_ready_queue_jobs(
        runs, tmp_path, {"remaining_budget_usd": 250.0},
        budget_halt_lock_path=halt,
        spawner=lambda cmd, _cwd, _log: (spawned.append(cmd) or 4242),
    )
    assert [x["id"] for x in launched] == ["arb1301_bm1_prewar_critic_router"]
    saved = [json.loads(ln) for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert saved[0]["status"] == "blocked_basin_retired"
    assert saved[1]["status"] == "launched"

    # 3. Verify 50/50 Structural-Leap Quota blocks a 4th consecutive EXPLOIT on a fresh unretired basin
    runs2 = tmp_path / "runs2"
    runs2.mkdir(parents=True, exist_ok=True)
    q2 = runs2 / "exp_queue.jsonl"
    q2_jobs = [
        {"id": f"e{i}", "pred_id": f"p{i}", "tier": "EXPLOIT", "cmd": "echo tweak", "status": "completed"}
        for i in range(3)
    ] + [
        {"id": "e4", "pred_id": "p4", "est_cost_usd": 1, "tier": "EXPLOIT", "cmd": "echo tweak4", "status": "queued"},
        {"id": "leap1", "pred_id": "p5", "est_cost_usd": 2, "tier": "LEAP", "cmd": "echo d192 fresh_init", "status": "queued"},
    ]
    q2.write_text("\n".join(json.dumps(j) for j in q2_jobs) + "\n", encoding="utf-8")
    launched2 = sup.dispatch_ready_queue_jobs(
        runs2, tmp_path, {"remaining_budget_usd": 250.0},
        budget_halt_lock_path=runs2 / "BUDGET_HALT.lock",
        spawner=lambda _cmd, _cwd, _log: 5151,
    )
    assert [x["id"] for x in launched2] == ["leap1"]
    saved2 = [json.loads(ln) for ln in q2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert saved2[3]["status"] == "blocked_leap_quota"
    assert saved2[4]["status"] == "launched"

    # 4. Verify Discounted UCB (gamma=0.85) + dynamic v18 engine awareness + prompt injection
    roi = council.compute_method_roi_ledger(runs, discount_gamma=0.85)
    assert "discounted_n_clean" in roi["families"]["es"]
    assert "live_promotions" in roi["families"]["es"]

    (tmp_path / "cpp" / "path2_staged" / "wave18-multi-victory").mkdir(parents=True)
    eng_blk = council.format_engine_reality_and_meta_audit_block(repo_dir=tmp_path)
    assert "v18 MULTI-VICTORY AVAILABLE" in eng_blk

    cfg = _make_cfg(tmp_path)
    prompt = sup.build_director_prompt(
        cfg, reasons=["idle"], active_waves=[], newly_finished=[], new_bugs=[],
        audit_surface=None, budget_state={"remaining_budget_usd": 260.0},
        plateau_telemetry=pt, method_roi_ledger=roi,
    )
    assert "5 STRUCTURAL-LEAP ISLANDS" in prompt
    assert "Idle Spot VMs cost $0" in prompt
    assert "QUEUE-ENFORCED" in prompt











def test_council_reports_consumed_episodes_by_actor_difficulty(tmp_path: Path) -> None:
    from fc_online_actor_worker import DIFF_TO_ID

    batch = tmp_path / "batch.npz"
    np.savez(
        batch,
        episode_id=[10, 10, 10, 11, 12],
        diff_id=[DIFF_TO_ID["immortal"]] * 4 + [DIFF_TO_ID["deity"]],
        official_outcome=[2, 2, 2, -1, 0],
    )
    report = council.audit_batch_distribution(batch)
    assert report["diff_row_share"] == {"immortal": 0.8, "deity": 0.2}
    assert report["ep_len_mean_by_diff"] == {"immortal": 2.0, "deity": 1.0}
    assert report["episodes_by_diff"] == {"immortal": 2, "deity": 1}
    assert report["positive_outcome_episode_share"] == 0.3333
    assert report["positive_outcome_row_share"] == 0.6


def test_council_shared_deadline_even_for_short_remainders(tmp_path, monkeypatch):
    clock = [0.]
    attempts = []

    class Hung:
        pid = 99999

        def communicate(self, timeout):
            if self.killed:
                return "", ""
            attempts.append(timeout)
            clock[0] += timeout
            raise council.subprocess.TimeoutExpired("hung", timeout)

        killed = False

    agents = []

    def launch(*a, **kw):
        agents.append(Hung())
        return agents[-1]

    monkeypatch.setattr(council.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(council.shutil, "which", lambda name: name)
    monkeypatch.setattr(council.subprocess, "Popen", launch)
    monkeypatch.setattr(council.os, "killpg", lambda *a: setattr(agents[-1], "killed", True))
    ok, _, _ = council.default_council_agent_runner("codex", "audit", tmp_path, 8)
    assert not ok and attempts and sum(attempts) <= 8


def test_council_timeout_then_empty_agy_recovers_under_deadline(tmp_path, monkeypatch):
    seen = []
    clock = [0.]

    class Provider:
        pid = 99999
        returncode = 0

        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.killed = False
            seen.append(cmd)

        def communicate(self, timeout):
            if self.cmd[0] == "codex" and not self.killed:
                clock[0] += timeout
                raise council.subprocess.TimeoutExpired("codex", timeout)
            if self.cmd[0] == "agy":
                clock[0] += 2
                return '{"status":"SUCCESS","response":""}', ""
            return "RESEARCH_HYPOTHESIS: test on paired seeds", ""

    monkeypatch.setattr(council.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(council.shutil, "which", lambda name: name)
    monkeypatch.setattr(council.os, "killpg", lambda *a: setattr(agents[0], "killed", True))
    agents = []

    def launch(cmd, **kwargs):
        agents.append(Provider(cmd, **kwargs))
        return agents[-1]

    monkeypatch.setattr(council.subprocess, "Popen", launch)
    ok, used, report = council.default_council_agent_runner("codex", "audit", tmp_path, 150)
    assert ok and used.startswith("claude") and report.startswith("RESEARCH_HYPOTHESIS")
    assert "--output-format" in seen[1] and "json" in seen[1]
    assert agents[0].killed and clock[0] < 150


def test_council_failed_cross_exam_degrades_health(tmp_path):
    cfg = _make_cfg(tmp_path)

    def runner(provider, prompt, cwd, timeout):
        if provider == "codex" and "Stage-2 Cross-Examiner" in prompt:
            return False, provider, "COUNCIL_AGENT_FAILED: timeout:codex"
        return True, provider, "report"

    data = council.run_two_stage_council(
        kind="scientific_research", repo_dir=tmp_path, runs_dir=cfg.runs_dir,
        registry_db=cfg.registry_db, cycle_idx=1, context_summary="test", agent_runner=runner)
    health = data["council_health"]
    assert health["degraded"] and health["seats_ok"] == 2 and health["cross_exams_ok"] == 1
    assert "timeout:codex" in health["failed_providers"][0]


def test_primary_metric_ignores_successful_nonpromotion(tmp_path):
    cfg = _make_cfg(tmp_path)
    rows = [dict(event="RESOLVE", pred_id=str(i), actual_cost_usd=cost, succeeded=True,
                 live_eval=True, verdict=v)
            for i, (cost, v) in enumerate([(9, "PROMOTE"), (5, "NO-PROMOTE"), (2, "NO-PROMOTE")])]
    (cfg.runs_dir / "research_predictions.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    prompt = sup.build_director_prompt(cfg, reasons=[], active_waves=[], newly_finished=[],
                                       new_bugs=[], audit_surface=None, budget_state={})
    primary = next(line for line in prompt.splitlines() if line.startswith("PRIMARY OPERATIONAL"))
    assert "logged_spend_since_last_promo=$7.0" in primary


def test_deity_cadence_requires_scored_valid_development_eval(tmp_path):
    cfg = _make_cfg(tmp_path)
    for tag, rate, status, options in [
        ("deity_complete", 0., "NO-PROMOTE", {}),
        ("deity_training", None, "COMPLETED", {}),
        ("deity_failed", 3., "CONFOUNDED", {}),
        ("deity_leak", 3., "TESTED", {"cp_leak": 1}),
        ("deity_sealed", 3., "TESTED", {"sealed": True}),
        ("deity_pending", 0., "RUNNING", {}),
    ]:
        mem.record_experiment(tag=tag, win_rate_pct=rate, verdict=status, db_path=cfg.registry_db,
                              config={"difficulties": ["deity"], "total_games": 36, **options})
    result = sup.summarize_progress_self_awareness(cfg.registry_db)
    assert result["last_dev_deity_tag"] == "deity_complete"
    assert result["exps_since_dev_deity"] == 5


def test_promotion_clock_uses_registry_timestamp_and_rejects_conflicts(tmp_path):
    cfg = _make_cfg(tmp_path)
    for tag, verdict in [("valid", "PROMOTE"), ("conflict", "NO-PROMOTE")]:
        mem.record_experiment(tag=tag, verdict="PROMOTE", config={"verdict": verdict},
                              ts_utc="2026-01-01T00:00:00Z", db_path=cfg.registry_db)
    stats = sup.summarize_lab_efficiency_telemetry(cfg.runs_dir, now_ts=1767229200)
    assert stats["last_promotion_tag"] == "valid"
    assert stats["hours_since_last_promotion"] == 1


def test_method_spend_includes_unclassified_resolutions(tmp_path):
    rows = [dict(event="RESOLVE", pred_id="a", tag="new_method", actual_cost_usd=5.5),
            dict(event="RESOLVE", pred_id="b", tag="critic_search", actual_cost_usd=1.25)]
    (tmp_path / "research_predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    roi = council.compute_method_roi_ledger(tmp_path)
    assert roi["total_resolved"] == 2 and roi["total_spend_usd"] == 6.75
    assert roi["unclassified_spend_usd"] == 5.5
    assert roi["families"]["critic_search"]["total_spend_usd"] == 1.25
