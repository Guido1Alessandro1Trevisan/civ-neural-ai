import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from civ_ai.civ5.eval.stats_ci import fit_plackett_luce_elo, spearman_rank_correlation
from fc_eval import evaluate_promotion_gate
from fc_lab_coord import enqueue_candidate
from fc_lab_ledger import DifficultyWinRecord, check_confirmation_eligibility


def _official(**fields):
    row = dict(difficulty="king", seat=0, rc=0, cp_leak=0, missing_audit=False,
               neural_ownership_pct=100, unhandled=0, summary_valid=True,
               official_ended=True, official_win=True, non_time_win=True,
               map="Pangaea", engine_hash="engine", db_hash="db", lua_hash="lua",
               major_civs={"0": "A", "1": "B"}, major_leaders={"0": "X", "1": "Y"},
               seat_civ="A", seat_leader="X")
    return {**row, **fields}


def test_plackett_luce_6seat_elo_and_spearman_calibration():
    # 6-seat multiplayer finish orders: strong > mid > weak consistently
    orders = [
        ["strong", "mid_a", "mid_b", "armD", "weak_a", "weak_b"],
        ["strong", "mid_b", "mid_a", "armD", "weak_b", "weak_a"],
        ["mid_a", "strong", "armD", "mid_b", "weak_a", "weak_b"],
        ["strong", "mid_a", "armD", "mid_b", "weak_b", "weak_a"],
    ] * 5
    elos = fit_plackett_luce_elo(orders, anchor_name="armD", anchor_elo=1500.0)
    assert elos["armD"] == 1500.0
    assert elos["strong"] > elos["mid_a"] > elos["armD"] > elos["weak_a"]

    assert spearman_rank_correlation([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == 1.0
    assert spearman_rank_correlation([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) == -1.0


def test_dev_ladder_avoids_zero_non_time_deadlock_and_1game_prince_veto():
    champ_rows = []
    chall_rows = []
    # 18 Prince seeds: champion 10/18, challenger 9/18 (-5.56pp, 1-game slip that old 5pp guard auto-vetoed!)
    for i in range(18):
        s = 899501 + i
        champ_rows.append({"difficulty": "prince", "seed": s, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 10, "non_time_win": False, "bankrupt_turns": 20})
        chall_rows.append({"difficulty": "prince", "seed": s, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 9, "non_time_win": False, "bankrupt_turns": 18})
    # 18 King seeds: champion 1/18, challenger 9/18 (+8 net official wins, 0 non-time wins)
    for i in range(18):
        s = 899501 + i
        champ_rows.append({"difficulty": "king", "seed": s, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 1, "non_time_win": False, "bankrupt_turns": 30})
        chall_rows.append({"difficulty": "king", "seed": s, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 9, "non_time_win": False, "bankrupt_turns": 25})

    champ_rows = [_official(**r) for r in champ_rows]
    chall_rows = [_official(**r) for r in chall_rows]

    # Legacy mode deadlocks on 0 vs 0 non_time_win + 1-game Prince drop
    legacy = evaluate_promotion_gate(chall_rows, champ_rows, target_difficulty="king", dev_ladder=False)
    assert legacy["verdict"] == "NO-PROMOTE"
    assert legacy["checks"]["fair_noninferior"] is False

    # Dev ladder mode cleanly promotes on paired official_win (+8 net wins) without 1-game Prince veto!
    ladder = evaluate_promotion_gate(chall_rows, champ_rows, target_difficulty="king", dev_ladder=True)
    assert ladder["verdict"] == "PROMOTE"
    assert ladder["checks"]["gate_metric"] == "official_win"
    assert ladder["checks"]["fair_noninferior"] is True


def test_deity_certified_strictly_requires_exact_36_sealed_seeds():
    # 36 dev seeds winning 30/36 (>50% Wilson CI low) must NOT award DEITY_CERTIFIED
    dev_deity = [
        {"difficulty": "deity", "seed": 899101 + i, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 30, "non_time_win": i < 20}
        for i in range(36)
    ]
    res_dev = evaluate_promotion_gate([_official(**r) for r in dev_deity], None)
    assert res_dev["deity_certified"] is False
    assert res_dev["deity_milestone"] == "EXCEPTIONAL"
    assert res_dev["checks"]["deity_sealed_seeds_exact"] is False

    # Exact 36 sealed seeds 900001..900036 winning 28/36 with cp_leak=0 -> DEITY_CERTIFIED!
    sealed_deity = [
        {"difficulty": "deity", "seed": 900001 + i, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 28, "non_time_win": i < 20}
        for i in range(36)
    ]
    res_sealed = evaluate_promotion_gate([_official(**r) for r in sealed_deity], None)
    assert res_sealed["deity_certified"] is True
    assert res_sealed["deity_milestone"] == "DEITY_CERTIFIED"
    assert res_sealed["checks"]["deity_sealed_seeds_exact"] is True


def test_preregistered_single_endpoint_ledger_eligibility_and_dead_end_memory(tmp_path: Path):
    wins = {"King": DifficultyWinRecord(n_games=36, official_time_wins=14, cp_leak=0)}
    ok, reasons = check_confirmation_eligibility(
        unassisted_official_wins=wins,
        paired_virgin_gate_passed=True,
        holm_bonferroni_passed=False,
        raw_p_value=0.02,
        primary_endpoint_preregistered=True,
    )
    assert ok is True and reasons == []

    # Institutional memory blocks silently retrying a DEAD_END tag
    hyp = ROOT / "experiments" / "hypotheses.jsonl"
    q = tmp_path / "candidates.jsonl"
    with pytest.raises(ValueError, match="DEAD_END"):
        enqueue_candidate(
            q,
            candidate_id="retry_lite64",
            checkpoint_path="/tmp/x.cvfc",
            engine_sha256="610ea0d8fdfc",
            baseline_id="armD",
            mechanism_tag="lite64_distill",
            hypotheses_path=hyp,
        )
    # Explicit override_reason succeeds
    rec = enqueue_candidate(
        q,
        candidate_id="retry_lite64_new_arch",
        checkpoint_path="/tmp/x.cvfc",
        engine_sha256="610ea0d8fdfc",
        baseline_id="armD",
        mechanism_tag="lite64_distill",
        override_reason="New MoE architecture with verified parity",
        hypotheses_path=hyp,
    )
    assert rec["override_reason"].startswith("New MoE")


@pytest.mark.parametrize("failed, missing, leaks", [
    ({"seed": 979196, "rc": 132, "cp_leak": -1, "missing_audit": True}, 1, 0),
    ({"rc": 0, "cp_leak": 0, "missing_audit": True}, 1, 0),
    ({"rc": 1, "cp_leak": 2}, 0, 2),
    ({"rc": 0, "summary_valid": False, "cp_leak": 0}, 0, 0),
    ({"rc": 0}, 1, 0),
    ({"cp_leak": -0.5}, 1, 0),
    ({"cp_leak": False}, 1, 0),
    ({"cp_leak": "unknown"}, 1, 0),
])
def test_attempted_games_cannot_disappear_from_audit(failed, missing, leaks):
    clean = {"seed": 979195, "rc": 0, "cp_leak": 0, "difficulty": "king"}
    assert evaluate_promotion_gate([clean])["checks"]["cp_leak_zero"]
    for challenger, champion in [([clean, failed], None), ([clean], [failed])]:
        gate = evaluate_promotion_gate(challenger, champion)
        assert gate["verdict"] == "NO-PROMOTE"
        assert gate["checks"]["cp_leak_zero"] is False
        assert gate["checks"]["missing_audit_games"] == missing
        assert gate["checks"]["total_cp_leak"] == leaks


def test_missing_audit_prevents_milestone_even_with_zero_counter():
    rows = [dict(difficulty="deity", seed=800000+i, official_win=True, cp_leak=0)
            for i in range(36)]
    rows[-1]["missing_audit"] = True
    assert evaluate_promotion_gate(rows)["deity_milestone"] == "NONE"

def test_referee_rejects_crash_without_counting_it_as_observed_leak(tmp_path):
    import json
    from fc_referee_audit import audit_sealed_seeds_and_eval

    path = tmp_path / "eval_games.jsonl"
    rows = [dict(rc=0, cp_leak=0), dict(rc=132, cp_leak=-1, missing_audit=True)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    issues, info = audit_sealed_seeds_and_eval(tmp_path, eval_jsonl_path=path)
    assert info["eval_cp_leak_rows"] == 0
    assert info["invalid_eval_rows"] == 1
    assert any(x["code"] == "INVALID_EVAL_AUDIT" and x["hard_violation"] for x in issues)


def test_promotion_requires_complete_unique_openings_and_build():
    a = [_official(seed=i) for i in range(36)]
    b = [_official(seed=i, official_win=False, non_time_win=False) for i in reversed(range(36))]
    assert evaluate_promotion_gate(a, b, n_boot=100)["verdict"] == "PROMOTE"
    for key, value in (("map", "Archipelago"), ("engine_hash", "other"), ("lua_hash", "other"),
                       ("db_hash", "other"), ("major_civs", {"0": "C"}), ("major_leaders", {}),
                       ("seed", None), ("seed", 34), ("seed", 99), ("unhandled", 1),
                       ("neural_ownership_pct", 99), ("official_ended", False)):
        bad = [{**b[0], key: value}, *b[1:]]
        gate = evaluate_promotion_gate(a, bad, n_boot=100)
        assert gate["checks"]["two_tier_verdict"] == "NO-PROMOTE", key
        assert gate["checks"]["n_paired_games"] == 0
    assert evaluate_promotion_gate(a, b[1:], n_boot=100)["verdict"] == "NO-PROMOTE"


def test_no_positional_pairs_with_one_missing_seed():
    from fc_eval import _pair_rows_by_key
    a = [_official(seed=i) for i in range(36)]
    b = [_official(seed=i, official_win=False, non_time_win=False) for i in range(36)]
    a[0].pop("seed")
    assert _pair_rows_by_key(a, b) == []
    assert evaluate_promotion_gate(a, b, n_boot=100)["verdict"] == "NO-PROMOTE"


def test_certification_counts_all_attempts(monkeypatch):
    import fc_eval
    monkeypatch.setattr(fc_eval, "SEALED_DEITY_SEEDS", set(range(36)))
    rows = [_official(seed=i, difficulty="deity", official_win=i < 23, non_time_win=i < 23)
            for i in range(36)]
    assert not evaluate_promotion_gate(rows)["deity_certified"]
    for extra in ([dict(rows[0], seed=None)] * 3, [dict(rows[0], rc=1)], [rows[0]]):
        gate = evaluate_promotion_gate(rows + extra)
        assert not gate["checks"]["deity_sealed_seeds_exact"]
        assert not gate["deity_certified"]


def test_futility_targets_requested_difficulty_and_possible_ladder_metrics():
    from fc_eval import evaluate_paired_batch_mathematical_futility as check
    a, b = ([_official(difficulty=d, seed=i, official_win=(d == "king") == side,
                       non_time_win=(d == "king") == side)
             for d in ("king", "emperor", "deity") for i in range(36)] for side in (True, False))
    early = [r for r in a if r["seed"] < 30], [r for r in b if r["seed"] < 30]
    rem = dict(king=6, emperor=6, deity=6)
    assert check(*early, remaining_pairs_by_diff=rem)["early_stop"]
    result = check(*early, remaining_pairs_by_diff=rem, target_difficulty="king")
    assert not result["early_stop"]
    assert result["checks"]["remaining_total_pairs"] == 6
    assert evaluate_promotion_gate(a, b, target_difficulty="king", n_boot=100)["verdict"] == "PROMOTE"
    # 4/36 is above 10%, but 4/41 can switch the gate back to official wins.
    c = [_official(seed=i, non_time_win=False) for i in range(36)]
    h = [_official(seed=i, non_time_win=i < 4, official_win=i < 4) for i in range(36)]
    assert not check(c, h, remaining_pairs_by_diff={"king": 5}, dev_ladder=True)["early_stop"]


def test_referee_discovers_all_current_arbitration_arms(tmp_path):
    from fc_referee_audit import audit_sealed_seeds_and_eval
    for i in range(5):
        path = tmp_path / "runs" / "arb1000" / "rep" / f"eval_{i}" / "eval_games.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text('{"rc": 0, "cp_leak": 0}\n' if i else '{"rc": 1}\n')
    findings, summary = audit_sealed_seeds_and_eval(tmp_path)
    assert summary["eval_files_checked"] == 5
    assert summary["invalid_eval_rows"] == 1 and findings[0]["hard_violation"]
    findings, _ = audit_sealed_seeds_and_eval(tmp_path, eval_jsonl_path=tmp_path / "missing")
    assert findings[0]["hard_violation"]


def test_current_learner_metrics_and_batch_discovery(tmp_path):
    import os
    from fc_council_runner import find_latest_training_batch
    from fc_referee_audit import _discover_latest_metrics_and_npz

    runs = tmp_path / "runs"
    old = runs / "online_rl" / "legacy" / "iter_0001"
    current = runs / "v13_example" / "rl_awr" / "iter_0004"
    archive = runs / "v13_example" / "audit"
    for folder in (old, current, archive):
        folder.mkdir(parents=True)
    for name in ("batch.npz", "metrics.json"):
        (old / name).touch()
        os.utime(old / name, (1, 1))
    metrics = current / "metrics.json"
    metrics.touch()
    assert _discover_latest_metrics_and_npz(tmp_path) == (metrics, None)
    batch = archive / "awr4.npz"
    batch.touch()
    (archive / "awr4_emp.npz").touch()
    (archive / "perm.npz").touch()
    assert _discover_latest_metrics_and_npz(tmp_path) == (metrics, batch)
    assert find_latest_training_batch(runs) == batch


def test_referee_prefers_current_arb_metrics_without_borrowing_older_batches(tmp_path):
    import os
    from fc_referee_audit import _discover_latest_metrics_and_npz

    runs = tmp_path / "runs"
    old = runs / "v13_cfgrpo_ab" / "rl_awr" / "iter_0004"
    live = runs / "arb1278_plan" / "rl" / "iter_0001"
    for ts, folder in enumerate((old, live), start=1):
        folder.mkdir(parents=True)
        for name in ("metrics.json", "batch.npz"):
            (folder / name).touch()
            os.utime(folder / name, (ts, ts))
    assert _discover_latest_metrics_and_npz(tmp_path) == (live / "metrics.json", live / "batch.npz")
    (live / "batch.npz").unlink()
    assert _discover_latest_metrics_and_npz(tmp_path) == (live / "metrics.json", None)
