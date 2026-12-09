import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fc_controller_harness import HarnessConfig, LabSnapshot, format_intervention_message, run_once
from fc_lab_coord import enqueue_candidate, summarize_candidate_queue, transition_candidate
from fc_taste import compute_taste_stats, format_taste_digest, load_dedup_outcomes, write_taste_scorecard_md


def test_auto_outcome_dedup_infra_ignore_and_auto_dead_end(tmp_path: Path):
    q = tmp_path / "candidates.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    hyp.write_text("", encoding="utf-8")
    outcomes = tmp_path / "taste_outcomes.jsonl"

    # Run 3 virgin failures on the same mechanism_tag -> should auto-mark DEAD_END!
    for i in range(3):
        cid = f"soup_fail_{i}"
        enqueue_candidate(
            q,
            candidate_id=cid,
            checkpoint_path=f"/tmp/{cid}.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            seed_panel=f"910{i}01..910{i}36",
            mechanism_tag="naive_soup",
            pred_p_pass=0.70,
            pred_delta_elo=40.0,
            predicted_effect="Merge improves Prince",
            hypotheses_path=hyp,
        )
        transition_candidate(q, cid, "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
        transition_candidate(
            q,
            cid,
            "rejected",
            gate_metrics={"delta_elo": -25.0, "net_wins": -2, "elapsed_sec": 720},
            outcomes_path=outcomes,
            hypotheses_path=hyp,
        )
        # Duplicate rejection must NOT double-count!
        transition_candidate(
            q,
            cid,
            "rejected",
            gate_metrics={"delta_elo": -25.0, "net_wins": -2},
            outcomes_path=outcomes,
            hypotheses_path=hyp,
        )

    # Infra error must NOT count as a mechanism failure
    enqueue_candidate(
        q,
        candidate_id="infra_crash_cand",
        checkpoint_path="/tmp/infra.cvfc",
        engine_sha256="9ea1fcea",
        baseline_id="armD",
        seed_panel="910901..910936",
        mechanism_tag="plan_pg_v23",
        pred_p_pass=0.60,
        hypotheses_path=hyp,
    )
    transition_candidate(
        q,
        "infra_crash_cand",
        "rejected",
        gate_metrics={"infra_error": True},
        outcomes_path=outcomes,
        hypotheses_path=hyp,
    )

    dedup = load_dedup_outcomes(outcomes)
    assert len(dedup) == 3

    # 4th silent retry of naive_soup is now mechanically BLOCKED by auto-written DEAD_END!
    with pytest.raises(ValueError, match="DEAD_END"):
        enqueue_candidate(
            q,
            candidate_id="soup_fail_3",
            checkpoint_path="/tmp/s3.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            mechanism_tag="naive_soup",
            hypotheses_path=hyp,
        )


def test_brier_skill_surprises_ucb_queue_ranking_and_scorecard_injection(tmp_path: Path):
    q = tmp_path / "candidates.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    hyp.write_text("", encoding="utf-8")
    outcomes = tmp_path / "taste_outcomes.jsonl"

    # Good mechanism passes twice with sharp high predictions
    for i in range(2):
        cid = f"good_{i}"
        enqueue_candidate(
            q,
            candidate_id=cid,
            checkpoint_path=f"/tmp/{cid}.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            seed_panel=f"920{i}01",
            mechanism_tag="v23_plan_pg",
            pred_p_pass=0.85,
        )
        transition_candidate(q, cid, "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
        transition_candidate(
            q,
            cid,
            "queued_rep2",
            gate_metrics={"delta_elo": 65.0, "net_wins": 7, "elapsed_sec": 900},
            outcomes_path=outcomes,
            hypotheses_path=hyp,
        )

    # Weak mechanism fails twice (one big surprise pred=0.90 -> 0)
    for i, pred in enumerate((0.10, 0.90)):
        cid = f"weak_{i}"
        enqueue_candidate(
            q,
            candidate_id=cid,
            checkpoint_path=f"/tmp/{cid}.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            seed_panel=f"930{i}01",
            mechanism_tag="narrow_def",
            pred_p_pass=pred,
        )
        transition_candidate(q, cid, "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
        transition_candidate(
            q,
            cid,
            "rejected",
            gate_metrics={"delta_elo": -50.0, "net_wins": -3, "elapsed_sec": 600},
            outcomes_path=outcomes,
            hypotheses_path=hyp,
        )

    stats = compute_taste_stats(outcomes)
    assert stats["n_outcomes"] == 4
    assert stats["mechanisms"]["v23_plan_pg"]["passes"] == 2
    assert stats["mechanisms"]["v23_plan_pg"]["smoothed_rate"] > stats["mechanisms"]["narrow_def"]["smoothed_rate"]
    # Biggest surprise must be weak_1 (pred=0.90 -> y=0, surprise=0.90)
    assert stats["top_surprises"][0]["candidate_id"] == "weak_1"

    # Queue ordering: queued_rep2 FIRST, then untried/strong ahead of weak_mech!
    enqueue_candidate(q, candidate_id="q_weak", checkpoint_path="/tmp/w.cvfc", engine_sha256="9ea1fcea", baseline_id="armD", mechanism_tag="narrow_def", state="queued_virgin")
    enqueue_candidate(q, candidate_id="q_good", checkpoint_path="/tmp/g.cvfc", engine_sha256="9ea1fcea", baseline_id="armD", mechanism_tag="v23_plan_pg", state="queued_virgin")
    enqueue_candidate(q, candidate_id="q_new", checkpoint_path="/tmp/n.cvfc", engine_sha256="9ea1fcea", baseline_id="armD", mechanism_tag="recurrent_plan", pred_p_pass=0.6, state="queued_virgin")

    summary = summarize_candidate_queue(q)
    ids = [r["candidate_id"] for r in summary["queued"]]
    # Rep2 candidates (good_0, good_1) ALWAYS go ahead of virgin candidates
    assert set(ids[:2]) == {"good_0", "good_1"}
    # Weak 0/2 mechanism MUST rank last behind strong & untried exploration!
    assert ids[-1] == "q_weak"

    # Compact <20-line markdown scorecard + dispatch injection
    md_path = tmp_path / "taste_scorecard.md"
    write_taste_scorecard_md(outcomes, hyp, md_path)
    md_lines = md_path.read_text(encoding="utf-8").splitlines()
    assert len(md_lines) <= 20
    assert "v23_plan_pg" in "\n".join(md_lines)

    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=q,
        outcomes_path=outcomes,
        scorecard_md_path=md_path,
        hypotheses_path=hyp,
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    snap = LabSnapshot(
        now_ts=1_765_000_000.0,
        total_virgin_gates=4,
        failed_virgin_gates=2,
        recent_zero_promo_streak=0,
        minutes_since_last_promotion=10.0,
        screens_per_hr=20.0,
        virgin_evals_per_hr=3.0,
        total_spend_usd=20.0,
        running_cpu_vms=["v1"],
        terminated_cpu_vms=["v2"],
        unclaimed_idle_vms=["v2"],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=summary["queued"],
        running_gates=[],
        active_subagents=4,
        active_tasks=2,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
    )
    msg = format_intervention_message([{"kind": "PROMOTION_QUEUE_IDLE", "reason": "test"}], snap, cfg)
    assert "TASTE(" in msg and "SURPRISES[" in msg and "v23_plan_pg" in msg
    res = run_once(cfg, snapshot_fn=lambda _: snap, inject_fn=lambda s, m: None, peer_critique_fn=lambda s, tr, c: {})
    assert res["snapshot"]["taste_outcomes"] == 4


def test_taste_stats_computed_once_per_heartbeat_and_reused(tmp_path: Path, monkeypatch):
    import fc_controller_harness as harness
    import fc_taste as taste

    q = tmp_path / "candidates.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    hyp.write_text("", encoding="utf-8")
    outcomes = tmp_path / "taste_outcomes.jsonl"
    md_path = tmp_path / "taste_scorecard.md"

    enqueue_candidate(
        q,
        candidate_id="cand_reuse_1",
        checkpoint_path="/tmp/c1.cvfc",
        engine_sha256="9ea1fcea",
        baseline_id="armD",
        seed_panel="950101",
        mechanism_tag="plan_pg_v23",
        pred_p_pass=0.80,
    )
    transition_candidate(q, "cand_reuse_1", "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
    transition_candidate(
        q,
        "cand_reuse_1",
        "queued_rep2",
        gate_metrics={"delta_elo": 55.0, "net_wins": 5, "elapsed_sec": 600},
        outcomes_path=outcomes,
        hypotheses_path=hyp,
    )

    real_compute = taste.compute_taste_stats
    call_count = {"n": 0}

    def counted_compute(path: Path):
        call_count["n"] += 1
        return real_compute(path)

    monkeypatch.setattr(taste, "compute_taste_stats", counted_compute)
    monkeypatch.setattr(harness, "compute_taste_stats", counted_compute)

    cfg = HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "l.jsonl",
        claims_dir=tmp_path / "claims",
        queue_path=q,
        outcomes_path=outcomes,
        scorecard_md_path=md_path,
        hypotheses_path=hyp,
        state_path=tmp_path / "s.json",
        decisions_path=tmp_path / "d.jsonl",
    )
    snap = LabSnapshot(
        now_ts=1_765_000_000.0,
        total_virgin_gates=4,
        failed_virgin_gates=5,
        recent_zero_promo_streak=5,
        minutes_since_last_promotion=150.0,
        screens_per_hr=12.0,
        virgin_evals_per_hr=2.0,
        total_spend_usd=10.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[{"candidate_id": "cand_reuse_1", "state": "queued_rep2"}],
        running_gates=[],
        active_subagents=4,
        active_tasks=1,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
    )
    injected = []
    res = run_once(
        cfg,
        snapshot_fn=lambda _: snap,
        inject_fn=lambda s, m: injected.append(m),
        peer_critique_fn=lambda s, tr, c: {},
    )
    assert res["injected"] is True
    assert call_count["n"] == 1
    assert "TASTE(n=1" in injected[0]
    assert md_path.exists() and "plan_pg_v23" in md_path.read_text(encoding="utf-8")


def test_paradigm_family_auto_retire_at_zero_of_five_blocks_tag_renaming(tmp_path: Path):
    from fc_taste import record_taste_outcome

    q = tmp_path / "candidates.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    hyp.write_text("", encoding="utf-8")
    outcomes = tmp_path / "taste_outcomes.jsonl"

    # 5 distinct mechanism_tags all under the same paradigm_family -> 0/5 must auto-retire paradigm_family!
    for i in range(5):
        cid = f"frozen_wave_{i}"
        enqueue_candidate(
            q,
            candidate_id=cid,
            checkpoint_path=f"/tmp/{cid}.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            seed_panel=f"960{i}01..960{i}36",
            mechanism_tag=f"renamed_mech_{i}",
            paradigm_family="offline_1step_frozen_ref",
            val_mean_sub_kl=0.015,
            anchor_mode="frozen_ref",
            pred_p_pass=0.55,
            hypotheses_path=hyp,
        )
        transition_candidate(q, cid, "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
        transition_candidate(
            q,
            cid,
            "rejected",
            gate_metrics={"delta_elo": -12.0, "net_wins": -1, "elapsed_sec": 600},
            outcomes_path=outcomes,
            hypotheses_path=hyp,
        )

    # Verify stats track canonical paradigm_families separately from renamed mechanism_tags
    stats = compute_taste_stats(outcomes)
    assert stats["n_outcomes"] == 5
    assert "offline_smdp_vgs" in stats["paradigm_families"]
    pf = stats["paradigm_families"]["offline_smdp_vgs"]
    assert pf["n"] == 5 and pf["passes"] == 0

    # Verify hypotheses.jsonl got a DEAD_END entry for canonical paradigm_family even though each mechanism_tag was only 0/1
    hyps = [json.loads(line) for line in hyp.read_text(encoding="utf-8").splitlines() if line.strip()]
    dead_pfams = [h for h in hyps if h.get("verdict") == "DEAD_END" and h.get("paradigm_family") == "offline_smdp_vgs"]
    assert len(dead_pfams) == 1

    # 6th attempt with yet another renamed mechanism_tag under the retired paradigm_family is mechanically BLOCKED!
    with pytest.raises(ValueError, match="paradigm_family='offline_smdp_vgs' matches DEAD_END"):
        enqueue_candidate(
            q,
            candidate_id="frozen_wave_5",
            checkpoint_path="/tmp/fw5.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            mechanism_tag="brand_new_tag_v6",
            paradigm_family="offline_1step_frozen_ref",
            hypotheses_path=hyp,
        )

    # Also verify legacy un-normalized DEAD_END paradigm_family in hypotheses.jsonl still blocks canonical enqueue!
    hyp_legacy = tmp_path / "hypotheses_legacy.jsonl"
    hyp_legacy.write_text(
        json.dumps({"id": "dead_legacy_pfam", "verdict": "DEAD_END", "paradigm_family": "offline_1step_frozen_ref"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="paradigm_family='offline_smdp_vgs' matches DEAD_END"):
        enqueue_candidate(
            q,
            candidate_id="legacy_dead_blocked",
            checkpoint_path="/tmp/leg.cvfc",
            engine_sha256="9ea1fcea",
            baseline_id="armD",
            mechanism_tag="brand_new_tag_v7",
            paradigm_family="offline_smdp_vgs",
            hypotheses_path=hyp_legacy,
        )

    # Also verify direct record_taste_outcome supports explicit paradigm_family kwarg (normalized to canonical 8)
    rec = record_taste_outcome(
        outcomes,
        hyp,
        candidate_rec={"candidate_id": "direct_c1", "mechanism_tag": "m_direct", "seed_panel": "p1"},
        prev_state="running_virgin",
        new_state="promoted",
        paradigm_family="online_moving_anchor",
    )
    assert rec is not None and rec["paradigm_family"] == "online_moving_prev"
    stats2 = compute_taste_stats(outcomes)
    assert stats2["paradigm_families"]["online_moving_prev"]["passes"] == 1


def test_paradigm_family_inference_fallback_and_read_only_reconcile_cli(tmp_path: Path, capsys):
    import fc_taste as taste

    # 1. Canonical <=8 inference mapping
    assert taste.infer_paradigm_family("armD_v24pk_vgs_tightkl_sub12lock") == "offline_smdp_vgs"
    assert taste.infer_paradigm_family("monotone_v4_pure_rl_crn") == "offline_smdp_vgs"
    assert taste.infer_paradigm_family("v25_online_rl_6iter", anchor_mode="moving_prev") == "online_moving_prev"
    assert taste.infer_paradigm_family("s17_dual_anchor_sub1_12", anchor_mode="dual_anchor") == "online_dual_anchor"
    assert taste.infer_paradigm_family("m1_ties70_soup") == "model_merge"
    assert taste.infer_paradigm_family("stage_e_backwards_curriculum") == "curriculum_bank"
    assert taste.infer_paradigm_family("") == ""

    # 2. Enqueue + transition with omitted paradigm_family infers canonical family and persists KL/anchor
    q = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "taste_outcomes.jsonl"
    hyp = tmp_path / "hypotheses.jsonl"
    hyp.write_text("", encoding="utf-8")

    rec_enq = enqueue_candidate(
        q,
        candidate_id="s15b_v2_test",
        checkpoint_path="/tmp/s15b.cvfc",
        engine_sha256="9518f897",
        baseline_id="armD",
        seed_panel="virgin_v24_911601_911636",
        mechanism_tag="armD_v24pk_vgs_tightkl_sub12lock",
        anchor_mode="frozen_ref",
        val_mean_sub_kl=0.021,
        pred_p_pass=0.35,
        hypotheses_path=hyp,
    )
    assert rec_enq["paradigm_family"] == "offline_smdp_vgs"
    assert rec_enq["val_mean_sub_kl"] == pytest.approx(0.021)
    assert rec_enq["anchor_mode"] == "frozen_ref"

    transition_candidate(q, "s15b_v2_test", "running_virgin", outcomes_path=outcomes, hypotheses_path=hyp)
    transition_candidate(
        q,
        "s15b_v2_test",
        "rejected",
        gate_metrics={"delta_elo": 2.4, "net_wins": 1},
        outcomes_path=outcomes,
        hypotheses_path=hyp,
    )

    # Append a legacy outcome row with empty paradigm_family -> compute_taste_stats still infers canonical family read-only
    legacy_row = {
        "ts": 1_765_000_000.0,
        "candidate_id": "legacy_s14_v5",
        "mechanism_tag": "m1_ties70_soup",
        "paradigm_family": "",
        "seed_panel": "virgin_911301_911336",
        "stage": "virgin",
        "passed": 0,
        "pred_p_pass": 0.5,
        "brier": 0.25,
        "surprise": 0.5,
    }
    with outcomes.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(legacy_row) + "\n")

    stats = compute_taste_stats(outcomes)
    assert stats["n_outcomes"] == 2
    assert set(stats["paradigm_families"].keys()) == {"offline_smdp_vgs", "model_merge"}
    dedup = load_dedup_outcomes(outcomes)
    assert dedup[0]["val_mean_sub_kl"] == pytest.approx(0.021)
    assert dedup[0]["anchor_mode"] == "frozen_ref"

    # 3. Read-only reconcile helper & CLI accurately separates matched vs pre-fc_taste unmatched gates (strict 1-to-1)
    ledger = tmp_path / "lab_velocity_ledger.jsonl"
    ledger_rows = [
        {
            "record_type": "virgin_gate",
            "wave_id": "virgin_pre_taste_1",
            "candidate": "soup6_conservative_all5",
            "panel_id": "virgin_899501_899518",
            "confirmed_improvement": False,
        },
        {
            "record_type": "virgin_gate",
            "wave_id": "virgin_s15b_v2_911601",
            "candidate": "s15b_v2_test",
            "seed_panel": "911601..911636",
            "promoted": False,
        },
        {
            "record_type": "virgin_gate",
            "wave_id": "virgin_s15b_v2_911601_dup",
            "candidate": "s15b_v2_test",
            "seed_panel": "911701..911736",
            "promoted": False,
        },
        {
            "record_type": "fast_screen",
            "wave_id": "fs_ignored",
            "candidate": "ignored_screen",
        },
    ]
    ledger_before = "\n".join(json.dumps(r) for r in ledger_rows) + "\n"
    ledger.write_text(ledger_before, encoding="utf-8")
    outcomes_before = outcomes.read_text(encoding="utf-8")

    rc = taste.main(["reconcile", "--ledger", str(ledger), "--outcomes", str(outcomes), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ledger_virgin_gates"] == 3
    assert rep["taste_outcomes"] == 2
    # Strict 1-to-1 matching: second gate for s15b_v2_test cannot reuse the already-matched outcome!
    assert rep["matched_count"] == 1
    assert rep["unmatched_count"] == 2
    assert rep["unmatched_gates"][0]["wave_id"] == "virgin_pre_taste_1"
    assert rep["unmatched_gates"][0]["inferred_paradigm_family"] == "model_merge"
    # Strictly read-only: zero file mutations
    assert ledger.read_text(encoding="utf-8") == ledger_before
    assert outcomes.read_text(encoding="utf-8") == outcomes_before
