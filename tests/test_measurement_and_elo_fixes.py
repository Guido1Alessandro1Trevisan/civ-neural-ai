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
    res_dev = evaluate_promotion_gate(dev_deity, None)
    assert res_dev["deity_certified"] is False
    assert res_dev["deity_milestone"] == "EXCEPTIONAL"
    assert res_dev["checks"]["deity_sealed_seeds_exact"] is False

    # Exact 36 sealed seeds 900001..900036 winning 28/36 with cp_leak=0 -> DEITY_CERTIFIED!
    sealed_deity = [
        {"difficulty": "deity", "seed": 900001 + i, "seat": 0, "rc": 0, "cp_leak": 0, "official_win": i < 28, "non_time_win": i < 20}
        for i in range(36)
    ]
    res_sealed = evaluate_promotion_gate(sealed_deity, None)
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
