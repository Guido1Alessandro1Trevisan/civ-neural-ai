"""Unit tests for Track 3 deliverables:
  - `scripts/audit_critic_ranking_and_fow_search.py` (pairwise ranking accuracy,
    NDCG@1, within-vs-cross Spearman, win-lift/$, online RL critic dissection,
    FoW leak audit flags, and $180 search allocation gate).
  - `scripts/run_arch_factorial_2x2.py` (`--dry-run` 4-arm config parity,
    frozen-anchor SHA-256 enforcement, sealed/train/eval seed isolation,
    2x2 main/interaction decomposition, equal-dollar efficiency report,
    and live-spend confirmation guard).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_critic_ranking_and_fow_search as aud  # noqa: E402
import run_arch_factorial_2x2 as fac  # noqa: E402


# ============================================================================
# 1. Critic Counterfactual-Ranking Audit Tests
# ============================================================================

def test_pairwise_ranking_accuracy_analytical_and_ties() -> None:
    # Perfect ordering: 3 pairs all correct
    r_perf = aud.compute_pairwise_ranking_accuracy([3.0, 2.0, 1.0], [10.0, 5.0, 0.0])
    assert r_perf["total_pairs"] == 3
    assert r_perf["accuracy"] == pytest.approx(1.0)

    # Fully inverted ordering: 0/3
    r_inv = aud.compute_pairwise_ranking_accuracy([1.0, 2.0, 3.0], [10.0, 5.0, 0.0])
    assert r_inv["total_pairs"] == 3
    assert r_inv["accuracy"] == pytest.approx(0.0)

    # Predicted tie on a non-tie outcome gets 0.5 credit; outcome tie is excluded
    r_tie = aud.compute_pairwise_ranking_accuracy([1.0, 1.0, 0.5], [2.0, 1.0, 1.0])
    # Pairs: (0,1) pred tie -> 0.5; (0,2) pred 1.0>0.5, true 2.0>1.0 -> 1.0; (1,2) outcome tie -> excluded
    assert r_tie["total_pairs"] == 2
    assert r_tie["outcome_ties"] == 1
    assert r_tie["pred_ties"] == 1
    assert r_tie["accuracy"] == pytest.approx(0.75)


def test_ndcg_at_k_handles_negative_returns_and_ties() -> None:
    # Top predicted picks true best -> NDCG@1 == 1.0 (even with negative returns)
    assert aud.compute_ndcg_at_k([0.9, 0.2, -0.5], [1.5, -0.2, -1.0], k=1) == pytest.approx(1.0)
    # Top predicted picks true worst -> NDCG@1 == 0.0
    assert aud.compute_ndcg_at_k([0.9, 0.2, -0.5], [-1.0, 0.2, 1.5], k=1) == pytest.approx(0.0)
    # Tied top predictions average gains -> (2.0 + 0.0)/2 / 2.0 == 0.5
    assert aud.compute_ndcg_at_k([1.0, 1.0, 0.0], [1.0, -1.0, 0.0], k=1) == pytest.approx(0.5)
    # All identical outcomes -> undefined (None)
    assert aud.compute_ndcg_at_k([1.0, 0.5, 0.1], [0.4, 0.4, 0.4], k=1) is None


def test_vgs_directory_audit_exposes_cross_vs_within_position_illusion(tmp_path: Path) -> None:
    """Construct a synthetic VGS report where cross-position Spearman is ~+1.0 (separating
    easy vs hard seeds) while within-position counterfactual ranking is inverted (~0%)."""
    results: List[Dict[str, Any]] = []
    for idx, base_level in enumerate([0.1, 0.5, 1.0, 1.5, 2.0]):
        # Within every position, stage1 ranks plan_01 ABOVE plan_02,
        # but in stage2 plan_02 beats baseline while plan_01 loses to baseline!
        results.append(
            {
                "save_id": f"pos_{idx}",
                "fork_t": 100,
                "baseline_stage1_v_end": base_level,
                "baseline_stage1_cap_risk_end": 0.0,
                "baseline_stage2_mean_score": base_level,
                "stage2_any_wins": 1 if idx == 4 else 0,
                "stage2_baseline_wins": 0,
                "stage2_any_nt_wins": 1 if idx == 4 else 0,
                "stage2_baseline_nt_wins": 0,
                "stage2_any_beam_cap_rescue": (idx == 0),
                "candidates": [
                    {
                        "plan_key": "plan_01",
                        "plan_id": 1,
                        "stage1_rank": 1,
                        "stage1_v_end": base_level + 0.20,
                        "stage1_cap_risk_end": 0.0,
                        "stage1_composite_score": base_level + 0.20,
                        "stage2_run": True,
                        "stage2_mean_score": base_level - 0.15,
                        "stage2_mean_delta_vs_baseline": -0.15,
                        "confirmed_beats_baseline": False,
                        "repeatable_on_disjoint_rng": False,
                    },
                    {
                        "plan_key": "plan_02",
                        "plan_id": 2,
                        "stage1_rank": 2,
                        "stage1_v_end": base_level + 0.05,
                        "stage1_cap_risk_end": 0.0,
                        "stage1_composite_score": base_level + 0.05,
                        "stage2_run": True,
                        "stage2_mean_score": base_level + 0.25,
                        "stage2_mean_delta_vs_baseline": +0.25,
                        "confirmed_beats_baseline": True,
                        "repeatable_on_disjoint_rng": True,
                    },
                ],
            }
        )

    vgs_dir = tmp_path / "synth_vgs"
    vgs_dir.mkdir()
    (vgs_dir / "report.json").write_text(
        json.dumps(
            {
                "track": "synth_illusion_vgs",
                "scoring_mode": "deity_v4_monotone",
                "search_config": {"lambda_risk": 1.0},
                "compute": {"total_est_usd": 2.0},
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    (vgs_dir / "cf_dpo_pairs.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "winner_plan_key": "ordinary",
                        "loser_plan_key": "plan_01",
                        "winner_won": False,
                        "winner_non_time_win": False,
                        "loser_won": False,
                        "winner_alive": True,
                        "loser_alive": False,
                        "cp_leak": 0,
                        "fow_violations": 0,
                    }
                ),
                json.dumps(
                    {
                        "winner_plan_key": "plan_02",
                        "loser_plan_key": "ordinary",
                        "winner_won": True,
                        "winner_non_time_win": True,
                        "loser_won": False,
                        "winner_alive": True,
                        "loser_alive": True,
                        "cp_leak": 0,
                        "fow_violations": 0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rep = aud.audit_vgs_directory(vgs_dir)
    # Cross-position correlation is high (because base_level varies 0.1..2.0!)
    assert rep["correlations"]["cross_position_spearman_s1_comp_vs_s2_score"] > 0.85
    # Yet within-position counterfactual ranking is terribly broken!
    assert rep["pairwise_ranking"]["beams_only_accuracy"] == pytest.approx(0.0)
    assert rep["ndcg"]["ndcg_at_1_beams_plus_baseline"] == pytest.approx(0.0)
    assert rep["correlations"]["within_position_spearman_delta_comp_vs_delta_s2"] < 0.0
    # Exact win-lift per dollar: 1 official / 1 non-time win flip over $2.0 = 0.50 flips/$
    assert rep["outcome_and_dollar_efficiency"]["official_win_flips_per_usd"] == pytest.approx(0.5)
    assert rep["outcome_and_dollar_efficiency"]["non_time_win_flips_per_usd"] == pytest.approx(0.5)
    assert rep["cf_dpo_pairs"]["ordinary_won_frac"] == pytest.approx(0.5)


def test_online_rl_critic_metrics_dissection_and_npz_decomposition(tmp_path: Path) -> None:
    metrics_p = tmp_path / "metrics.json"
    metrics_p.write_text(
        json.dumps(
            {
                "offline_val": {
                    "val_explained_variance": 0.47632,
                    "val_v_loss": 2.84611,
                    "val_win_brier": 0.1332,
                    "val_win_prob_thresh": 0.7196,
                    "val_cap_risk_auroc": 0.93082,
                    "val_cf_rank_loss": None,
                    "val_cf_active_mb_frac": None,
                }
            }
        ),
        encoding="utf-8",
    )
    npz_p = tmp_path / "batch.npz"
    # 100 episodes: 40 elim (-1), 40 surv (0), 19 time win (1), 1 non-time win (2)
    ep_ids = np.repeat(np.arange(100, dtype=np.int64), 10)
    oo_ep = np.array([-1] * 40 + [0] * 40 + [1] * 19 + [2] * 1, dtype=np.int8)
    oo = np.repeat(oo_ep, 10)
    diff = np.repeat(np.array([4] * 40 + [2] * 40 + [0] * 19 + [1] * 1, dtype=np.uint8), 10)
    ret = np.where(oo == -1, 0.35, np.where(oo == 0, 0.50, np.where(oo == 1, 1.05, 1.90))).astype(np.float32)
    np.savez(npz_p, returns=ret, official_outcome=oo, diff_id=diff, episode_id=ep_ids)

    res = aud.audit_online_rl_critic_metrics(metrics_p, batch_npz_path=npz_p)
    assert res["counterfactual_ranking_measured"] is False
    assert res["batch_decomposition"]["non_time_win_episode_frac"] == pytest.approx(0.01)
    assert res["batch_decomposition"]["r2_explained_by_4class_outcome"] == pytest.approx(1.0)
    assert any("UNMEASURED_COUNTERFACTUAL_RANKING" in w for w in res["diagnostic_warnings"])
    assert any("NON_TIME_WIN_SCARCITY" in w for w in res["diagnostic_warnings"])


def test_fow_audit_detects_leaky_vs_clean_search_sources() -> None:
    # 1) Leaky source (fixed --seed + CIV5_FC_SEED + model=None fallback + no belief resampling)
    leaky_src = """
class ValueGuidedBeamSearch:
    def search(self, pos):
        cmd = ["--seed", str(int(pos.seed)), "--load-save", str(pos.save_path)]
        env = {"CIV5_FC_SEED": "101"}
        if model is None:
            v_end = 0.0
    def extract_cf_dpo_pairs_from_search_results(self):
        by_rng.setdefault(int(fr.rng_seed), []).append(fr)
        t_bucket = max(0, int(rec_copy["turn"])) // 5
"""
    leaky_rep = aud.audit_fow_search_source(leaky_src, source_name="leaky.py")
    assert leaky_rep["fow_clean"] is False
    assert "GROUND_TRUTH_SEED_FORK_LEAK" in leaky_rep["finding_codes"]
    assert "POLICY_ONLY_RNG_PERTURBATION" in leaky_rep["finding_codes"]
    assert "MISSING_BELIEF_RESAMPLING" in leaky_rep["finding_codes"]
    assert "SILENT_MODEL_NONE_FALLBACK" in leaky_rep["finding_codes"]
    assert "CLAIRVOYANT_SINGLE_WORLD_SELECTION" in leaky_rep["finding_codes"]
    assert "POST_DIVERGENCE_CF_GROUP_POLLUTION" in leaky_rep["finding_codes"]

    # 2) Clean FoW belief-resampled source
    clean_src = """
class ValueGuidedBeamSearch:
    def search(self, pos, belief_particle_seeds=(11, 22, 33, 44)):
        particles = resample_fow_belief(pos, belief_particle_seeds)
        return particles
"""
    clean_rep = aud.audit_fow_search_source(clean_src, source_name="clean.py")
    assert clean_rep["fow_clean"] is True
    assert clean_rep["severity_counts"]["CRITICAL"] == 0
    assert clean_rep["severity_counts"]["HIGH"] == 0

    # 3) Real local scripts/fc_value_guided_search.py MUST be flagged non-clean
    local_vgs = REPO_ROOT / "scripts" / "fc_value_guided_search.py"
    if local_vgs.is_file():
        real_rep = aud.audit_fow_search_file(local_vgs)
        assert real_rep["fow_clean"] is False
        assert "MISSING_BELIEF_RESAMPLING" in real_rep["finding_codes"]


def test_search_allocation_gate_blocks_on_failures_and_passes_when_clean() -> None:
    bad_vgs = {
        "pooled_pairwise_beams_plus_baseline_accuracy": 0.50,
        "pooled_ndcg_at_1": 0.49,
        "mean_within_position_delta_spearman": 0.12,
        "non_time_win_flips_per_usd": 0.0,
    }
    bad_fow = {"fow_clean": False, "finding_codes": ["GROUND_TRUTH_SEED_FORK_LEAK"]}
    bad_rl = {"counterfactual_ranking_measured": False}
    gate_block = aud.evaluate_critic_search_gate(bad_vgs, bad_fow, rl_critic_audit=bad_rl)
    assert gate_block["verdict"] == "BLOCK"
    assert gate_block["approved_for_search_spend"] is False
    assert gate_block["n_failed_checks"] == 6

    good_vgs = {
        "pooled_pairwise_beams_plus_baseline_accuracy": 0.72,
        "pooled_ndcg_at_1": 0.81,
        "mean_within_position_delta_spearman": 0.44,
        "non_time_win_flips_per_usd": 0.80,
    }
    good_fow = {"fow_clean": True, "finding_codes": []}
    good_rl = {"counterfactual_ranking_measured": True}
    gate_go = aud.evaluate_critic_search_gate(good_vgs, good_fow, rl_critic_audit=good_rl)
    assert gate_go["verdict"] == "GO"
    assert gate_go["approved_for_search_spend"] is True
    assert gate_go["n_failed_checks"] == 0


# ============================================================================
# 2. Budget-Matched 2x2 Architecture Factorial Runner Tests
# ============================================================================

def test_frozen_anchor_verification_and_sha256_mismatch(tmp_path: Path) -> None:
    anchor = tmp_path / "s22_pi0001.cvfc"
    payload = b"CVFC_MOCK_FROZEN_ANCHOR_BYTES_V1"
    anchor.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    info = fac.verify_frozen_anchor(anchor, expected_sha256=good_sha)
    assert info["exists"] is True
    assert info["sha256"] == good_sha
    assert info["synthetic_dry_run"] is False

    # Wrong SHA-256 must fail loudly
    with pytest.raises(fac.FactorialParityError, match="SHA-256 mismatch"):
        fac.verify_frozen_anchor(anchor, expected_sha256="0" * 64)

    # Missing anchor fails loudly in live mode, allowed only when dry-run synthetic enabled
    missing = tmp_path / "missing.cvfc"
    with pytest.raises(fac.FactorialParityError, match="not found"):
        fac.verify_frozen_anchor(missing, allow_synthetic_in_dry_run=False)
    synth = fac.verify_frozen_anchor(missing, allow_synthetic_in_dry_run=True)
    assert synth["synthetic_dry_run"] is True
    assert len(synth["sha256"]) == 64


def test_arm_config_parity_enforces_single_anchor_equal_budget_and_seed_isolation() -> None:
    cfg = fac.SharedFactorialConfig(
        frozen_anchor_sha256="a" * 64,
        bptt_treatment_steps=16,
        sample_budget_decisions=360_000,
        sample_budget_episodes=288,
        train_seed_base=1_850_001,
        eval_seed_base=940_001,
    )
    arms = fac.build_factorial_2x2_arms(cfg)
    assert [a.arm_id for a in arms] == ["A", "B", "C", "D"]
    assert (arms[0].varlen_tokens, arms[0].bptt_steps, arms[0].engine_profile) == (False, 1, "v25_3")
    assert (arms[1].varlen_tokens, arms[1].bptt_steps, arms[1].engine_profile) == (True, 1, "v26_varlen")
    assert (arms[2].varlen_tokens, arms[2].bptt_steps, arms[2].engine_profile) == (False, 16, "v25_3")
    assert (arms[3].varlen_tokens, arms[3].bptt_steps, arms[3].engine_profile) == (True, 16, "v26_varlen")

    parity = fac.assert_arm_config_parity(arms)
    assert parity["status"] == "PASS"
    assert parity["sealed_seed_overlap"] is False
    assert parity["train_eval_seed_overlap"] is False

    # Mutate Arm B's sample budget -> MUST raise FactorialParityError
    bad_budget_arms = list(arms)
    bad_budget_arms[1] = dataclasses.replace(arms[1], sample_budget_decisions=500_000)
    with pytest.raises(fac.FactorialParityError, match="sample_budget_decisions"):
        fac.assert_arm_config_parity(bad_budget_arms)

    # Mutate Arm C's frozen anchor -> MUST raise FactorialParityError
    bad_anchor_arms = list(arms)
    bad_anchor_arms[2] = dataclasses.replace(arms[2], frozen_anchor_sha256="b" * 64)
    with pytest.raises(fac.FactorialParityError, match="frozen_anchor_sha256"):
        fac.assert_arm_config_parity(bad_anchor_arms)

    # Mutate s22e parity fields (anchor_mode, curriculum_stage, min_t100_cities, lr) -> MUST raise loudly
    for field_name, bad_val in (
        ("anchor_mode", "moving_prev"),
        ("curriculum_stage", "prince_king"),
        ("min_t100_cities", 3.5),
        ("lr", 3e-5),
    ):
        bad_arms = list(arms)
        bad_arms[1] = dataclasses.replace(arms[1], **{field_name: bad_val})
        with pytest.raises(fac.FactorialParityError, match=field_name):
            fac.assert_arm_config_parity(bad_arms)

    # Eval seed overlapping sealed 900001..900036 -> MUST raise FactorialParityError
    sealed_cfg = dataclasses.replace(cfg, eval_seed_base=900_001)
    with pytest.raises(fac.FactorialParityError, match="sealed panel"):
        fac.build_factorial_2x2_arms(sealed_cfg)

    # Train/eval seed overlap -> MUST raise FactorialParityError
    overlap_cfg = dataclasses.replace(cfg, train_seed_base=940_010, eval_seed_base=940_001)
    with pytest.raises(fac.FactorialParityError, match="overlaps virgin eval"):
        fac.build_factorial_2x2_arms(overlap_cfg)


def test_dry_run_2x2_end_to_end_report_and_analytical_contrasts(tmp_path: Path) -> None:
    anchor = tmp_path / "dev_anchor.cvfc"
    anchor.write_bytes(b"FROZEN_DEV_ANCHOR_S22_PI0001")
    out_dir = tmp_path / "factorial_out"

    rc = fac.main(
        [
            "--dry-run",
            "--experiment-id",
            "test_2x2_bptt8",
            "--anchor-cvfc",
            str(anchor),
            "--bptt-steps",
            "8",
            "--sample-budget-decisions",
            "360000",
            "--sample-budget-episodes",
            "288",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    rep_json = out_dir / "factorial_2x2_report.json"
    rep_md = out_dir / "factorial_2x2_report.md"
    assert rep_json.is_file()
    assert rep_md.is_file()

    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep["dry_run"] is True
    assert rep["anchor_verification"]["exists"] is True
    assert rep["parity_audit"]["status"] == "PASS"
    assert rep["budget"]["under_budget"] is True
    assert rep["selection"]["all_arms_zero_cp_leak"] is True
    assert rep["selection"]["winner_by_dollar_efficiency"] in {"A", "B", "C", "D"}

    # Verify equal sample budget + required metrics logged on EVERY arm
    for arm_id in ("A", "B", "C", "D"):
        arm = rep["arms"][arm_id]
        assert arm["samples_trained"] == 360_000
        assert arm["total_usd"] > 0.0
        assert arm["total_usd"] == pytest.approx(arm["cpu_usd"] + arm["gpu_usd"], abs=1e-3)
        assert set(arm["eval"]["by_difficulty"].keys()) == {"prince", "king", "emperor", "deity"}
        assert set(arm["eval"]["by_map"].keys()) == {"Pangaea.lua", "Continents.lua", "Archipelago.lua"}
        assert arm["eval"]["xray_mean_nc_turn"] is not None
        assert arm["eval"]["xray_mean_edu_turn"] is not None
        assert arm["eval"]["xray_mean_combat_kd_ratio"] is not None
        assert "win_lift_pp_per_usd" in arm["efficiency"]
        assert "win_lift_pp_per_100k_samples" in arm["efficiency"]

    # Verify exact analytical 2x2 factorial main effects and interaction formula
    eff = rep["factorial_effects"]["official_win_rate_pp"]
    a, b, c, d = eff["A"], eff["B"], eff["C"], eff["D"]
    assert eff["obs_main_effect"] == pytest.approx(0.5 * ((b - a) + (d - c)), abs=1e-3)
    assert eff["bptt_main_effect"] == pytest.approx(0.5 * ((c - a) + (d - b)), abs=1e-3)
    assert eff["interaction_effect"] == pytest.approx((d - c) - (b - a), abs=1e-3)


def test_live_execute_requires_explicit_confirm_live_spend_guard(tmp_path: Path) -> None:
    anchor = tmp_path / "dev_anchor.cvfc"
    anchor.write_bytes(b"FROZEN_DEV_ANCHOR_S22_PI0001")
    cfg = fac.SharedFactorialConfig(frozen_anchor_cvfc=str(anchor))

    with pytest.raises(PermissionError, match="confirm-live-spend"):
        fac.run_factorial_2x2(
            cfg,
            out_dir=tmp_path / "live_blocked",
            dry_run=False,
            confirm_live_spend=False,
        )


def test_default_binaries_cli_flags_and_verified_train_eval_commands(tmp_path: Path) -> None:
    import fc_online_rl as online_rl

    # 1. Verify s22e proven hyperparams & default binary paths under /home/guido/civ5-work/bin/
    cfg_def = fac.SharedFactorialConfig()
    assert cfg_def.binary_v25_3 == "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2"
    assert cfg_def.binary_v26_varlen == "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2"
    assert cfg_def.lr == pytest.approx(1e-5)
    assert cfg_def.anchor_mode == "dual_anchor"
    assert cfg_def.curriculum_stage == "all4_balanced"
    assert cfg_def.min_t100_cities == pytest.approx(3.0)
    assert cfg_def.n_rl_iters == 6
    assert cfg_def.sample_budget_decisions == 1_080_000
    assert cfg_def.sample_budget_episodes == 864
    assert cfg_def.games_per_vm == 48
    assert cfg_def.shared_gpu_queue is True

    # 2. Verify CLI isolation & s22e parity flags
    anchor = tmp_path / "dev_anchor.cvfc"
    anchor.write_bytes(b"FROZEN_ANCHOR_CLI_TEST")
    out_dir = tmp_path / "cli_dry"
    rc = fac.main(
        [
            "--dry-run",
            "--sequential-arms",
            "--anchor-cvfc", str(anchor),
            "--cpu-vms", "civ5-rl-w1,civ5-rl-w2",
            "--gpu-vm", "civ5-rl-gpu-v2",
            "--v25-bin", "/custom/bin/v25_3",
            "--v26-bin", "/custom/bin/v26_varlen",
            "--bptt-k", "16",
            "--n-iters", "3",
            "--sample-budget-decisions", "540000",
            "--games-per-vm", "24",
            "--lr", "1e-5",
            "--anchor-mode", "dual_anchor",
            "--curriculum-stage", "all4_balanced",
            "--min-t100-cities", "3.0",
            "--shared-gpu-queue",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "factorial_summary.json").is_file()
    assert (out_dir / "FACTORIAL_REPORT.md").is_file()
    rep = json.loads((out_dir / "factorial_summary.json").read_text(encoding="utf-8"))

    # 3. Verify build_arm_train_command emits all required s22e & sample-parity flags
    parser = online_rl.build_arg_parser()
    # Check whether sibling has already registered --max-decisions-per-update / --shared-gpu-queue
    run_subparser = parser._subparsers._group_actions[0].choices["run"]
    registered_opts = set(run_subparser._option_string_actions.keys())

    def _strip_pending_sibling_flags(cmd_args: List[str]) -> List[str]:
        out: List[str] = []
        i = 0
        while i < len(cmd_args):
            tok = cmd_args[i]
            if tok == "--max-decisions-per-update" and tok not in registered_opts:
                i += 2
                continue
            if tok == "--shared-gpu-queue" and tok not in registered_opts:
                i += 1
                continue
            out.append(tok)
            i += 1
        return out

    for arm_id in ("A", "B", "C", "D"):
        t_cmd = rep["planned_commands"][arm_id]["train"]
        assert t_cmd[1].endswith("fc_online_rl.py")
        assert t_cmd[2] == "run"
        assert "--cpu-vms" in t_cmd and t_cmd[t_cmd.index("--cpu-vms") + 1] == "civ5-rl-w1,civ5-rl-w2"
        assert "--gpu-vm" in t_cmd and t_cmd[t_cmd.index("--gpu-vm") + 1] == "civ5-rl-gpu-v2"
        assert "--games-per-vm" in t_cmd and t_cmd[t_cmd.index("--games-per-vm") + 1] == "24"
        assert "--max-iterations" in t_cmd and t_cmd[t_cmd.index("--max-iterations") + 1] == "3"
        assert "--anchor-mode" in t_cmd and t_cmd[t_cmd.index("--anchor-mode") + 1] == "dual_anchor"
        assert "--frozen-ref-cvfc" in t_cmd and t_cmd[t_cmd.index("--frozen-ref-cvfc") + 1] == str(anchor)
        assert "--curriculum-stage" in t_cmd and t_cmd[t_cmd.index("--curriculum-stage") + 1] == "all4_balanced"
        assert "--min-t100-cities" in t_cmd and float(t_cmd[t_cmd.index("--min-t100-cities") + 1]) == pytest.approx(3.0)
        assert "--lr" in t_cmd and float(t_cmd[t_cmd.index("--lr") + 1]) == pytest.approx(1e-5)
        assert "--min-decisions-per-update" in t_cmd and t_cmd[t_cmd.index("--min-decisions-per-update") + 1] == "180000"
        assert "--max-decisions-per-update" in t_cmd and t_cmd[t_cmd.index("--max-decisions-per-update") + 1] == "180000"
        assert "--resume" in t_cmd
        assert "--shared-gpu-queue" in t_cmd
        assert "--bptt-len" in t_cmd
        assert "--bptt-burn-in" in t_cmd
        assert "--work-dir" in t_cmd

        parse_args_list = _strip_pending_sibling_flags(list(t_cmd[2:]))
        if arm_id in ("B", "D"):
            assert t_cmd[t_cmd.index("--engine-profile") + 1] == "v26_varlen"
            assert t_cmd[t_cmd.index("--binary") + 1] == "/custom/bin/v26_varlen"
            if "v26_varlen" not in getattr(run_subparser._option_string_actions["--engine-profile"], "choices", ()):
                parse_args_list[parse_args_list.index("v26_varlen")] = "v25_3"
        parsed = parser.parse_args(parse_args_list)
        assert parsed.cmd == "run"
        assert parsed.cpu_vms == "civ5-rl-w1,civ5-rl-w2"
        assert parsed.gpu_vm == "civ5-rl-gpu-v2"
        assert parsed.games_per_vm == 24
        assert parsed.max_iterations == 3
        assert parsed.anchor_mode == "dual_anchor"
        assert parsed.frozen_ref_cvfc == str(anchor)
        assert parsed.curriculum_stage == "all4_balanced"
        assert parsed.min_t100_cities == pytest.approx(3.0)
        assert parsed.lr == pytest.approx(1e-5)
        assert parsed.resume is True
        if "--max-decisions-per-update" in registered_opts:
            assert parsed.max_decisions_per_update == 180_000
        if "--shared-gpu-queue" in registered_opts:
            assert parsed.shared_gpu_queue is True
        assert parsed.bptt_len == (1 if arm_id in ("A", "B") else 16)
        assert parsed.bptt_burn_in == (0 if arm_id in ("A", "B") else 4)

    # 3b. Verify --no-shared-gpu-queue omits --shared-gpu-queue
    out_dir_noq = tmp_path / "cli_dry_noq"
    rc_noq = fac.main(
        [
            "--dry-run",
            "--anchor-cvfc", str(anchor),
            "--no-shared-gpu-queue",
            "--out-dir", str(out_dir_noq),
        ]
    )
    assert rc_noq == 0
    rep_noq = json.loads((out_dir_noq / "factorial_summary.json").read_text(encoding="utf-8"))
    for arm_id in ("A", "B", "C", "D"):
        assert "--shared-gpu-queue" not in rep_noq["planned_commands"][arm_id]["train"]

    # 4. Verify build_arm_eval_command invokes fc_eval_fleet.py with comma-separated --vms + CIV5_FC_VARLEN_WORLD=1 on B & D
    for arm_id in ("A", "B", "C", "D"):
        e_cmd = rep["planned_commands"][arm_id]["eval"]
        e_env = rep["planned_commands"][arm_id]["eval_env"]
        if arm_id in ("B", "D"):
            assert e_cmd[:2] == ["env", "CIV5_FC_VARLEN_WORLD=1"]
            assert e_env["CIV5_FC_VARLEN_WORLD"] == "1"
            script_idx = 3
        else:
            assert "CIV5_FC_VARLEN_WORLD=1" not in e_cmd
            assert "CIV5_FC_VARLEN_WORLD" not in e_env
            script_idx = 1
        assert e_cmd[script_idx].endswith("fc_eval_fleet.py")
        assert "--mode" in e_cmd and e_cmd[e_cmd.index("--mode") + 1] == "sealed"
        assert "--seed-start" in e_cmd
        assert "--n-seeds" in e_cmd and e_cmd[e_cmd.index("--n-seeds") + 1] == "9"
        assert "--vms" in e_cmd and e_cmd[e_cmd.index("--vms") + 1] == "civ5-rl-w1,civ5-rl-w2"
        assert "--physical-cores" in e_cmd
        assert "--strict-zero-leak" in e_cmd


def test_live_execute_outcome_aggregation_end_to_end(tmp_path: Path) -> None:
    """Prove live `--execute --confirm-live-spend` runs train+eval and parses real manifests & eval JSONL."""
    anchor = tmp_path / "dev_anchor.cvfc"
    anchor.write_bytes(b"FROZEN_ANCHOR_LIVE_PARSER_TEST")

    # Known win counts out of 12 games per arm (2 diffs x 2 maps x 3 seeds = 12 games):
    # Anchor: 2/12 (16.67%), A: 4/12 (33.33%), B: 6/12 (50.0%), C: 5/12 (41.67%), D: 9/12 (75.0%)
    win_plan = {
        "frozen_dev_anchor": 2,
        "armA_L64_bptt1": 4,
        "armB_varlen_bptt1": 6,
        "armC_L64_bptt8": 5,
        "armD_varlen_bptt8": 9,
    }
    spend_plan = {
        "armA_L64_bptt1": 10.0,
        "armB_varlen_bptt1": 12.0,
        "armC_L64_bptt8": 12.0,
        "armD_varlen_bptt8": 15.0,
    }
    invoked: List[List[str]] = []

    def fake_runner(cmd: List[str]) -> int:
        invoked.append(list(cmd))
        if any(str(tok).endswith("fc_online_rl.py") for tok in cmd):
            arm_name = cmd[cmd.index("--lineage-id") + 1]
            work_dir = Path(cmd[cmd.index("--work-dir") + 1])
            (work_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            ckpt = work_dir / "checkpoints" / "pi_0001.cvfc"
            ckpt.write_bytes(f"CKPT_{arm_name}".encode("utf-8"))
            (work_dir / "iter_0001").mkdir(parents=True, exist_ok=True)
            (work_dir / "iter_0001" / "metrics.json").write_text(
                json.dumps(
                    {
                        "elapsed_s": 300.0,
                        "offline_val": {
                            "val_explained_variance": 0.55 if "varlen" in arm_name else 0.48,
                            "val_cap_risk_auroc": 0.94,
                            "val_win_brier": 0.12,
                            "val_cf_pairwise_acc": 0.62,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (work_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "lineage_id": arm_name,
                        "current_cvfc": str(ckpt),
                        "session_spend_usd": spend_plan[arm_name],
                        "history": [
                            {
                                "iteration": 1,
                                "telemetry": {
                                    "decisions": 100_000,
                                    "games_completed": 64,
                                    "actor_wall_s": 600.0,
                                    "train_wall_s": 300.0,
                                    "cp_leak": 0,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return 0

        if any(str(tok).endswith("fc_eval_fleet.py") for tok in cmd):
            tag = cmd[cmd.index("--tag") + 1]
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            target_wins = win_plan[tag]
            rows = []
            idx_g = 0
            for diff in ("prince", "king"):
                for mp in ("Pangaea.lua", "Archipelago.lua"):
                    for s_off in range(3):
                        won = idx_g < target_wins
                        nt = won and (idx_g % 2 == 0)
                        rows.append(
                            {
                                "arm": "challenger",
                                "rc": 0,
                                "difficulty": diff,
                                "map": mp,
                                "seed": 940001 + idx_g,
                                "official_win": won,
                                "non_time_win": nt,
                                "time_win": won and not nt,
                                "cap_lost": not won and (idx_g >= 9),
                                "t200_sci": 140.0 + target_wins * 5.0,
                                "bankrupt_turns": 12.0,
                                "nc_turn": 95.0,
                                "edu_turn": 135.0,
                                "combat_kd_ratio": 1.25,
                                "cp_leak": 0,
                            }
                        )
                        idx_g += 1
            (out_dir / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            (out_dir / "eval_summary.json").write_text(
                json.dumps({"tag": tag, "wall_s": 120.0, "total_games": len(rows)}),
                encoding="utf-8",
            )
            return 0

        raise AssertionError(f"Unexpected command: {cmd}")

    cfg = fac.SharedFactorialConfig(
        experiment_id="live_agg_test",
        frozen_anchor_cvfc=str(anchor),
        bptt_treatment_steps=8,
        sample_budget_decisions=100_000,
        sample_budget_episodes=64,
        n_rl_iters=1,
        difficulties=("prince", "king"),
        maps=("Pangaea.lua", "Archipelago.lua"),
        eval_seeds_per_cell=3,
        cpu_vms="civ5-rl-w1,civ5-rl-w2",
        gpu_vm="civ5-rl-gpu-v2",
    )
    out_dir = tmp_path / "live_out"
    rep = fac.run_factorial_2x2(
        cfg,
        out_dir=out_dir,
        dry_run=False,
        confirm_live_spend=True,
        command_runner=fake_runner,
        parallel_arms=False,
    )

    # 1 anchor eval + 4*(1 train + 1 eval) = 9 commands total
    assert len(invoked) == 9
    assert rep["dry_run"] is False
    assert (out_dir / "factorial_summary.json").is_file()
    assert (out_dir / "FACTORIAL_REPORT.md").is_file()
    assert (out_dir / "factorial_2x2_report.json").is_file()
    assert (out_dir / "factorial_2x2_report.md").is_file()

    # Exact 2x2 factorial contrasts on official_win_rate_pp:
    # A=33.33, B=50.00, C=41.67, D=75.00
    # obs_main = 0.5*((50-33.33)+(75-41.67)) = +25.0pp
    # bptt_main = 0.5*((41.67-33.33)+(75-50)) = +16.67pp
    # interaction = (75-41.67)-(50-33.33) = +16.67pp
    eff = rep["factorial_effects"]["official_win_rate_pp"]
    assert eff["obs_main_effect"] == pytest.approx(25.0, abs=0.1)
    assert eff["bptt_main_effect"] == pytest.approx(16.67, abs=0.1)
    assert eff["interaction_effect"] == pytest.approx(16.67, abs=0.1)
    assert rep["selection"]["winner_by_dollar_efficiency"] == "D"
    assert rep["selection"]["winner_by_sample_efficiency"] == "D"
    assert rep["arms"]["D"]["efficiency"]["win_lift_pp_per_100k_samples"] == pytest.approx(58.33, abs=0.1)
    assert rep["arms"]["D"]["val_explained_variance"] == pytest.approx(0.55, abs=1e-4)
    assert rep["arms"]["D"]["eval"]["xray_mean_nc_turn"] == pytest.approx(95.0, abs=0.1)


def test_arm_file_lock_raises_on_concurrent_owner_and_releases(tmp_path: Path) -> None:
    """Atomic POSIX flock on `.arm_<id>.lock` blocks duplicate launchers and releases in finally."""
    lock_dir = tmp_path / "locked_run"
    with fac.arm_file_lock(lock_dir, "A") as lock_path:
        assert lock_path == lock_dir / ".arm_A.lock"
        assert lock_path.is_file()
        # Concurrent acquisition on same arm MUST fail immediately
        with pytest.raises(RuntimeError, match="already locked"):
            with fac.arm_file_lock(lock_dir, "A"):
                pass
        # Different arm remains lockable independently
        with fac.arm_file_lock(lock_dir, "B") as lock_b:
            assert lock_b == lock_dir / ".arm_B.lock"

    # Once released, re-acquiring Arm A succeeds
    with fac.arm_file_lock(lock_dir, "A"):
        pass

    # Also verify run_factorial_2x2 refuses to collide with an already-locked Arm A
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_LOCK_TEST")
    out_dir = tmp_path / "live_locked"
    anchor_eval_dir = out_dir / "eval" / "frozen_dev_anchor"
    anchor_eval_dir.mkdir(parents=True, exist_ok=True)
    # Pre-complete anchor eval so we go straight to Arm A lock acquisition
    rows = [
        {
            "arm": "challenger",
            "rc": 0,
            "difficulty": "prince",
            "map": "Pangaea.lua",
            "seed": 940001 + i,
            "official_win": True,
            "non_time_win": True,
            "time_win": False,
            "cap_lost": False,
            "t200_sci": 150.0,
            "bankrupt_turns": 0.0,
            "cp_leak": 0,
        }
        for i in range(2)
    ]
    (anchor_eval_dir / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (anchor_eval_dir / "eval_summary.json").write_text(
        json.dumps({"tag": "frozen_dev_anchor", "n_games": 2, "wall_s": 10.0}),
        encoding="utf-8",
    )

    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=1,
        sample_budget_decisions=10_000,
        sample_budget_episodes=8,
    )
    with fac.arm_file_lock(out_dir, "A"):
        with pytest.raises(RuntimeError, match="Arm A is already locked"):
            fac.run_factorial_2x2(
                cfg,
                out_dir=out_dir,
                dry_run=False,
                confirm_live_spend=True,
                command_runner=lambda cmd: 0,
                parallel_arms=False,
            )


def test_strict_eval_completion_check_rejects_partial_jsonl_and_short_summary(tmp_path: Path) -> None:
    """Partial eval_games.jsonl or eval_summary.json with n_games < expected MUST NOT skip eval."""
    # 1. Unit checks on is_eval_complete()
    d_only_jsonl = tmp_path / "only_jsonl"
    d_only_jsonl.mkdir()
    (d_only_jsonl / "eval_games.jsonl").write_text('{"rc":0}\n{"rc":0}\n', encoding="utf-8")
    assert fac.is_eval_complete(d_only_jsonl, expected_eval_games=2) is False

    d_short_summ = tmp_path / "short_summary"
    d_short_summ.mkdir()
    (d_short_summ / "eval_summary.json").write_text(json.dumps({"n_games": 11}), encoding="utf-8")
    assert fac.is_eval_complete(d_short_summ, expected_eval_games=12) is False

    d_ok_n = tmp_path / "ok_n_games"
    d_ok_n.mkdir()
    (d_ok_n / "eval_summary.json").write_text(json.dumps({"n_games": 12}), encoding="utf-8")
    assert fac.is_eval_complete(d_ok_n, expected_eval_games=12) is True

    d_ok_tot = tmp_path / "ok_total_games"
    d_ok_tot.mkdir()
    (d_ok_tot / "eval_summary.json").write_text(json.dumps({"total_games": 12}), encoding="utf-8")
    assert fac.is_eval_complete(d_ok_tot, expected_eval_games=12) is True

    # 2. Live resume integration test:
    #    - Anchor has ONLY partial eval_games.jsonl -> MUST re-run!
    #    - Arm A has eval_summary.json with n_games=2 (< 4 expected) -> MUST re-run!
    #    - Arm B has complete eval_summary.json with n_games=4 -> MUST skip!
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_RESUME_CHECK")
    out_dir = tmp_path / "resume_run"
    eval_root = out_dir / "eval"
    train_root = out_dir / "train"

    def _make_rows(n: int) -> List[Dict[str, Any]]:
        out = []
        idx = 0
        for d in ("prince", "king"):
            for m in ("Pangaea.lua",):
                for _ in range(2):
                    if idx < n:
                        out.append(
                            {
                                "arm": "challenger",
                                "rc": 0,
                                "difficulty": d,
                                "map": m,
                                "seed": 940001 + idx,
                                "official_win": True,
                                "non_time_win": True,
                                "time_win": False,
                                "cap_lost": False,
                                "t200_sci": 145.0,
                                "bankrupt_turns": 2.0,
                                "cp_leak": 0,
                            }
                        )
                    idx += 1
        return out

    # Pre-mark all 4 arms' training as done so only evals are tested
    for arm_name in ("armA_L64_bptt1", "armB_varlen_bptt1", "armC_L64_bptt8", "armD_varlen_bptt8"):
        tdir = train_root / arm_name
        (tdir / "checkpoints").mkdir(parents=True, exist_ok=True)
        ckpt = tdir / "checkpoints" / "pi_0001.cvfc"
        ckpt.write_bytes(b"DONE_CKPT")
        (tdir / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "iteration": 1,
                    "accepted_updates": 1,
                    "rollbacks": 0,
                    "current_cvfc": str(ckpt),
                    "history": [{"iteration": 1, "telemetry": {"decisions": 50_000, "games_completed": 20}}],
                }
            ),
            encoding="utf-8",
        )

    # Anchor: partial eval_games.jsonl ONLY (no eval_summary.json) -> must NOT skip
    (eval_root / "frozen_dev_anchor").mkdir(parents=True, exist_ok=True)
    (eval_root / "frozen_dev_anchor" / "eval_games.jsonl").write_text(
        json.dumps(_make_rows(1)[0]) + "\n", encoding="utf-8"
    )
    # Arm A: eval_summary.json with n_games=2 (< 4) -> must NOT skip
    (eval_root / "armA_L64_bptt1").mkdir(parents=True, exist_ok=True)
    (eval_root / "armA_L64_bptt1" / "eval_summary.json").write_text(
        json.dumps({"n_games": 2, "wall_s": 5.0}), encoding="utf-8"
    )
    # Arm B: complete eval_summary.json with n_games=4 -> MUST skip
    (eval_root / "armB_varlen_bptt1").mkdir(parents=True, exist_ok=True)
    (eval_root / "armB_varlen_bptt1" / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in _make_rows(4)) + "\n", encoding="utf-8"
    )
    (eval_root / "armB_varlen_bptt1" / "eval_summary.json").write_text(
        json.dumps({"n_games": 4, "wall_s": 12.0}), encoding="utf-8"
    )

    eval_tags_ran: List[str] = []

    def fake_eval_runner(cmd: List[str]) -> int:
        assert any(str(tok).endswith("fc_eval_fleet.py") for tok in cmd)
        tag = cmd[cmd.index("--tag") + 1]
        eval_tags_ran.append(tag)
        od = Path(cmd[cmd.index("--out-dir") + 1])
        od.mkdir(parents=True, exist_ok=True)
        rows = _make_rows(4)
        (od / "eval_games.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        (od / "eval_summary.json").write_text(
            json.dumps({"tag": tag, "n_games": len(rows), "wall_s": 15.0}),
            encoding="utf-8",
        )
        return 0

    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        difficulties=("prince", "king"),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,  # 2 * 1 * 2 = 4 expected eval games
        n_rl_iters=1,
        sample_budget_decisions=50_000,
        sample_budget_episodes=20,
    )
    fac.run_factorial_2x2(
        cfg,
        out_dir=out_dir,
        dry_run=False,
        confirm_live_spend=True,
        command_runner=fake_eval_runner,
    )
    assert "frozen_dev_anchor" in eval_tags_ran
    assert "armA_L64_bptt1" in eval_tags_ran
    assert "armB_varlen_bptt1" not in eval_tags_ran
    assert "armC_L64_bptt8" in eval_tags_ran
    assert "armD_varlen_bptt8" in eval_tags_ran


def test_parallel_arms_balanced_3_3_3_3_sharding_and_shared_a100_queue(tmp_path: Path) -> None:
    """14 VMs across 4 parallel arms MUST shard strictly 3/3/3/3 (2 spares) on matched US A100 queue."""
    vms_14 = [f"civ5-rl-w{i:02d}" for i in range(1, 15)]
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_SHARD_TEST")

    # 1. Direct unit test of shard_cpu_vms_balanced
    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        frozen_anchor_sha256="a" * 64,
        cpu_vms=",".join(vms_14),
        cpu_vm_count=14,
        gpu_vm="civ5-rl-learner",
        shared_gpu_queue=True,
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=1,
        sample_budget_decisions=60_000,
        sample_budget_episodes=48,
    )
    arms = fac.build_factorial_2x2_arms(cfg)
    shards, spares = fac.shard_cpu_vms_balanced(vms_14, arms)
    assert shards == {
        "A": "civ5-rl-w01,civ5-rl-w05,civ5-rl-w09",
        "B": "civ5-rl-w02,civ5-rl-w06,civ5-rl-w10",
        "C": "civ5-rl-w03,civ5-rl-w07,civ5-rl-w11",
        "D": "civ5-rl-w04,civ5-rl-w08,civ5-rl-w12",
    }
    assert spares == ["civ5-rl-w13", "civ5-rl-w14"]
    all_assigned = [v for s in shards.values() for v in s.split(",")]
    assert len(all_assigned) == 12
    assert len(set(all_assigned)) == 12

    # 2. Live parallel_arms execution with shared_gpu_queue=True -> all 4 arms get 3 VMs & civ5-rl-learner
    train_cmds_seen: Dict[str, List[str]] = {}
    eval_cmds_seen: Dict[str, List[str]] = {}

    def parallel_fake_runner(cmd: List[str]) -> int:
        if any(str(tok).endswith("fc_online_rl.py") for tok in cmd):
            arm_name = cmd[cmd.index("--lineage-id") + 1]
            train_cmds_seen[arm_name] = list(cmd)
            wd = Path(cmd[cmd.index("--work-dir") + 1])
            (wd / "checkpoints").mkdir(parents=True, exist_ok=True)
            ckpt = wd / "checkpoints" / "pi_0001.cvfc"
            ckpt.write_bytes(b"PAR_CKPT")
            (wd / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "iteration": 1,
                        "accepted_updates": 1,
                        "rollbacks": 0,
                        "current_cvfc": str(ckpt),
                        "history": [{"iteration": 1, "telemetry": {"decisions": 60_000, "games_completed": 48}}],
                    }
                ),
                encoding="utf-8",
            )
            return 0
        if any(str(tok).endswith("fc_eval_fleet.py") for tok in cmd):
            tag = cmd[cmd.index("--tag") + 1]
            eval_cmds_seen[tag] = list(cmd)
            od = Path(cmd[cmd.index("--out-dir") + 1])
            od.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "arm": "challenger",
                    "rc": 0,
                    "difficulty": "prince",
                    "map": "Pangaea.lua",
                    "seed": 940001 + i,
                    "official_win": True,
                    "non_time_win": True,
                    "time_win": False,
                    "cap_lost": False,
                    "t200_sci": 140.0,
                    "bankrupt_turns": 1.0,
                    "cp_leak": 0,
                }
                for i in range(2)
            ]
            (od / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (od / "eval_summary.json").write_text(
                json.dumps({"tag": tag, "n_games": 2, "wall_s": 10.0}),
                encoding="utf-8",
            )
            return 0
        raise AssertionError(f"Unexpected cmd: {cmd}")

    live_cfg = dataclasses.replace(cfg, frozen_anchor_sha256="")
    rep = fac.run_factorial_2x2(
        live_cfg,
        out_dir=tmp_path / "par_shared_gpu",
        dry_run=False,
        confirm_live_spend=True,
        command_runner=parallel_fake_runner,
        parallel_arms=True,
    )
    assert rep["parallel_sharding"]["spare_cpu_vms"] == ["civ5-rl-w13", "civ5-rl-w14"]
    expected_by_name = {
        "armA_L64_bptt1": shards["A"],
        "armB_varlen_bptt1": shards["B"],
        "armC_L64_bptt8": shards["C"],
        "armD_varlen_bptt8": shards["D"],
    }
    for arm_name, exp_vms in expected_by_name.items():
        tc = train_cmds_seen[arm_name]
        ec = eval_cmds_seen[arm_name]
        assert tc[tc.index("--cpu-vms") + 1] == exp_vms
        assert len(tc[tc.index("--cpu-vms") + 1].split(",")) == 3
        assert tc[tc.index("--gpu-vm") + 1] == "civ5-rl-learner"
        assert "--shared-gpu-queue" in tc
        # Eval command MUST pass comma-separated VM names, NOT integer count
        assert ec[ec.index("--vms") + 1] == exp_vms

    # 3. With shared_gpu_queue=False and no overrides, Arms B/C/D fall back to burst_l4 without --shared-gpu-queue
    no_q_cfg = dataclasses.replace(live_cfg, shared_gpu_queue=False)
    rep_noq = fac.run_factorial_2x2(
        no_q_cfg,
        out_dir=tmp_path / "par_no_shared_gpu",
        dry_run=True,
        parallel_arms=True,
    )
    assert rep_noq["parallel_sharding"]["arm_gpus"] == {
        "A": "civ5-rl-learner",
        "B": "burst_l4",
        "C": "burst_l4",
        "D": "burst_l4",
    }
    for arm_id in ("A", "B", "C", "D"):
        assert "--shared-gpu-queue" not in rep_noq["planned_commands"][arm_id]["train"]


def test_zero_accepted_updates_warning_and_no_fake_sample_fallback(tmp_path: Path) -> None:
    """0 accepted updates MUST warn visibly and actual_samples_trained=0 MUST NEVER be faked."""
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_ZERO_ACCEPT_TEST")
    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        frozen_anchor_sha256="c" * 64,
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=6,
        sample_budget_decisions=1_080_000,
        sample_budget_episodes=864,
    )
    arms = fac.build_factorial_2x2_arms(cfg)

    # Create a 100%-rollback Arm A with 0 recorded decisions & 0 accepted updates
    train_a = tmp_path / "train" / arms[0].arm_name
    eval_a = tmp_path / "eval" / arms[0].arm_name
    train_a.mkdir(parents=True)
    eval_a.mkdir(parents=True)
    (train_a / "manifest.json").write_text(
        json.dumps(
            {
                "lineage_id": arms[0].arm_name,
                "iteration": 6,
                "accepted_updates": 0,
                "rollbacks": 6,
                "session_spend_usd": 14.5,
                "history": [
                    {
                        "iteration": i,
                        "decision": "rollback",
                        "rolled_back": True,
                        "telemetry": {"decisions": 0, "games_completed": 0, "decisions_per_turn": 16.0},
                    }
                    for i in range(1, 7)
                ],
            }
        ),
        encoding="utf-8",
    )
    eval_rows = [
        {
            "arm": "challenger",
            "rc": 0,
            "difficulty": "prince",
            "map": "Pangaea.lua",
            "seed": 940001 + i,
            "official_win": (i == 0),
            "non_time_win": (i == 0),
            "time_win": False,
            "cap_lost": False,
            "t200_sci": 130.0,
            "bankrupt_turns": 5.0,
            "cp_leak": 0,
        }
        for i in range(2)
    ]
    (eval_a / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
    )
    (eval_a / "eval_summary.json").write_text(
        json.dumps({"n_games": 2, "wall_s": 25.0}), encoding="utf-8"
    )

    out_a = fac.parse_live_arm_outcome(
        cfg,
        arms[0],
        train_arm_dir=train_a,
        eval_arm_dir=eval_a,
        final_checkpoint=str(anchor),
    )
    assert out_a.samples_trained == 0  # NEVER silently substituted with 1_080_000 or 360_000!
    assert out_a.episodes_trained == 0
    assert out_a.attempted_updates == 6
    assert out_a.accepted_updates == 0
    assert out_a.rollbacks == 6
    assert out_a.decisions_per_turn == pytest.approx(16.0)

    # Build full 4-arm live report and verify FACTORIAL_REPORT.md warnings & methodology notes
    base_cells = out_a.eval_cells
    anchor_out = dataclasses.replace(out_a, arm_id="ANCHOR", arm_name="frozen_dev_anchor", total_usd=0.0)
    arm_outcomes = [
        out_a,
        dataclasses.replace(
            out_a,
            arm_id="B",
            arm_name=arms[1].arm_name,
            factor_obs="VarLen_64_192",
            factor_bptt=1,
            samples_trained=1_080_000,
            episodes_trained=864,
            attempted_updates=6,
            accepted_updates=6,
            rollbacks=0,
        ),
        dataclasses.replace(
            out_a,
            arm_id="C",
            arm_name=arms[2].arm_name,
            factor_obs="L64",
            factor_bptt=8,
            samples_trained=1_080_000,
            episodes_trained=864,
            attempted_updates=6,
            accepted_updates=5,
            rollbacks=1,
        ),
        dataclasses.replace(
            out_a,
            arm_id="D",
            arm_name=arms[3].arm_name,
            factor_obs="VarLen_64_192",
            factor_bptt=8,
            samples_trained=1_080_000,
            episodes_trained=864,
            attempted_updates=6,
            accepted_updates=6,
            rollbacks=0,
            eval_cells=base_cells,
        ),
    ]
    parity = fac.assert_arm_config_parity(arms)
    rep = fac.compute_factorial_2x2_report(
        cfg,
        arms,
        anchor_out,
        arm_outcomes,
        anchor_verification={"path": str(anchor), "sha256": "c" * 64, "exists": True},
        parity_audit=parity,
    )
    assert rep["arms"]["A"]["samples_trained"] == 0
    assert rep["arms"]["A"]["actual_samples_trained"] == 0
    assert rep["arms"]["A"]["accepted_updates"] == 0
    assert rep["arms"]["A"]["attempted_updates"] == 6
    assert rep["arms"]["A"]["rollbacks"] == 6
    assert rep["arms"]["A"]["zero_accepted_updates"] is True
    assert rep["selection"]["zero_accepted_update_arms"] == ["A"]
    assert rep["selection"]["zero_sample_arms"] == ["A"]

    md = fac.render_factorial_markdown(rep)
    assert "WARN: 0 accepted updates — identical to anchor!" in md
    assert "BPTT=8 decisions" in md
    assert "16.00" in md and "decisions/turn" in md
    assert "2nd-panel matched evaluation" in md
    assert "Arm D" in md


def test_arm_gpus_multiplicity_forces_shared_gpu_queue_false_on_unique_gpus(tmp_path: Path) -> None:
    """Unique per-arm `--arm-gpus` must force `shared_gpu_queue=False` so each arm stops its own A100."""
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_ARM_GPU_MULTIPLICITY")
    base_cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        cpu_vms=",".join(f"civ5-rl-w{i:02d}" for i in range(1, 13)),
        cpu_vm_count=12,
        gpu_vm="civ5-rl-learner",
        shared_gpu_queue=True,
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=1,
        sample_budget_decisions=60_000,
        sample_budget_episodes=48,
    )

    # 1. 4 unique dedicated A100s -> EVERY arm gets shared_gpu_queue=False (even with cfg.shared_gpu_queue=True)
    rep_unique = fac.run_factorial_2x2(
        base_cfg,
        out_dir=tmp_path / "unique_4_gpus",
        dry_run=True,
        parallel_arms=True,
        arm_gpu_overrides={
            "A": "civ5-rl-learner",
            "B": "civ5-rl-learner-2",
            "C": "civ5-rl-learner-3",
            "D": "civ5-rl-learner-4",
        },
    )
    assert rep_unique["parallel_sharding"]["shared_gpu_queue"] == {
        "A": False,
        "B": False,
        "C": False,
        "D": False,
    }
    for arm_id in ("A", "B", "C", "D"):
        assert "--shared-gpu-queue" not in rep_unique["planned_commands"][arm_id]["train"]

    # 2. 4 arms sharing 1 GPU -> EVERY arm keeps shared_gpu_queue=True
    rep_shared = fac.run_factorial_2x2(
        base_cfg,
        out_dir=tmp_path / "shared_1_gpu",
        dry_run=True,
        parallel_arms=True,
        arm_gpu_overrides={
            "A": "civ5-rl-learner",
            "B": "civ5-rl-learner",
            "C": "civ5-rl-learner",
            "D": "civ5-rl-learner",
        },
    )
    assert rep_shared["parallel_sharding"]["shared_gpu_queue"] == {
        "A": True,
        "B": True,
        "C": True,
        "D": True,
    }
    for arm_id in ("A", "B", "C", "D"):
        assert "--shared-gpu-queue" in rep_shared["planned_commands"][arm_id]["train"]

    # 3. Partial sharing (A+B share one GPU, C and D each have unique GPUs)
    rep_mixed = fac.run_factorial_2x2(
        base_cfg,
        out_dir=tmp_path / "mixed_gpus",
        dry_run=True,
        parallel_arms=True,
        arm_gpu_overrides={
            "A": "civ5-rl-learner",
            "B": "civ5-rl-learner",
            "C": "civ5-rl-learner-3",
            "D": "civ5-rl-learner-4",
        },
    )
    assert rep_mixed["parallel_sharding"]["shared_gpu_queue"] == {
        "A": True,
        "B": True,
        "C": False,
        "D": False,
    }
    assert "--shared-gpu-queue" in rep_mixed["planned_commands"]["A"]["train"]
    assert "--shared-gpu-queue" in rep_mixed["planned_commands"]["B"]["train"]
    assert "--shared-gpu-queue" not in rep_mixed["planned_commands"]["C"]["train"]
    assert "--shared-gpu-queue" not in rep_mixed["planned_commands"]["D"]["train"]


def test_halted_or_incomplete_zero_update_arm_skips_eval_cleanly(tmp_path: Path) -> None:
    """Halted / zero-update arms exiting rc=0 MUST be marked halted and skip fc_eval_fleet.py."""
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_HALT_SKIP_EVAL")
    eval_tags_invoked: List[str] = []

    def fake_runner(cmd: List[str]) -> int:
        if any(str(tok).endswith("fc_online_rl.py") for tok in cmd):
            arm_name = cmd[cmd.index("--lineage-id") + 1]
            wd = Path(cmd[cmd.index("--work-dir") + 1])
            (wd / "checkpoints").mkdir(parents=True, exist_ok=True)
            ckpt = wd / "checkpoints" / "pi_0001.cvfc"
            ckpt.write_bytes(b"CKPT")
            if arm_name == "armA_L64_bptt1":
                manifest = {
                    "lineage_id": arm_name,
                    "status": "budget_halted",
                    "iteration": 0,
                    "accepted_updates": 0,
                    "rollbacks": 0,
                    "current_cvfc": str(anchor),
                    "history": [],
                }
            elif arm_name == "armB_varlen_bptt1":
                manifest = {
                    "lineage_id": arm_name,
                    "status": "HALTED_ROLLBACK_CIRCUIT_BREAKER",
                    "iteration": 3,
                    "accepted_updates": 0,
                    "rollbacks": 3,
                    "current_cvfc": str(anchor),
                    "history": [
                        {"iteration": i, "decision": "rollback", "rolled_back": True, "telemetry": {"decisions": 0}}
                        for i in range(1, 4)
                    ],
                }
            elif arm_name == "armC_L64_bptt8":
                manifest = {
                    "lineage_id": arm_name,
                    "status": "stopped",
                    "iteration": 2,
                    "accepted_updates": 0,
                    "rollbacks": 2,
                    "current_cvfc": str(anchor),
                    "history": [
                        {"iteration": i, "decision": "rollback", "rolled_back": True, "telemetry": {"decisions": 0}}
                        for i in range(1, 3)
                    ],
                }
            else:
                manifest = {
                    "lineage_id": arm_name,
                    "status": "completed",
                    "iteration": 6,
                    "accepted_updates": 6,
                    "rollbacks": 0,
                    "current_cvfc": str(ckpt),
                    "session_spend_usd": 12.0,
                    "history": [
                        {"iteration": i, "telemetry": {"decisions": 10_000, "games_completed": 8}}
                        for i in range(1, 7)
                    ],
                }
            (wd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            return 0

        if any(str(tok).endswith("fc_eval_fleet.py") for tok in cmd):
            tag = cmd[cmd.index("--tag") + 1]
            eval_tags_invoked.append(tag)
            od = Path(cmd[cmd.index("--out-dir") + 1])
            od.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "arm": "challenger",
                    "rc": 0,
                    "difficulty": "prince",
                    "map": "Pangaea.lua",
                    "seed": 940001 + i,
                    "official_win": (tag != "frozen_dev_anchor" or i == 0),
                    "non_time_win": (tag != "frozen_dev_anchor"),
                    "time_win": False,
                    "cap_lost": False,
                    "t200_sci": 140.0,
                    "bankrupt_turns": 2.0,
                    "cp_leak": 0,
                }
                for i in range(2)
            ]
            (od / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (od / "eval_summary.json").write_text(
                json.dumps({"tag": tag, "n_games": 2, "wall_s": 10.0}),
                encoding="utf-8",
            )
            return 0

        raise AssertionError(f"Unexpected cmd: {cmd}")

    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=6,
        sample_budget_decisions=60_000,
        sample_budget_episodes=48,
        cpu_vms="civ5-rl-w1,civ5-rl-w2",
    )
    rep = fac.run_factorial_2x2(
        cfg,
        out_dir=tmp_path / "halted_live",
        dry_run=False,
        confirm_live_spend=True,
        command_runner=fake_runner,
        parallel_arms=False,
    )
    # Only anchor and healthy Arm D ran eval; halted Arms A, B, C NEVER launched fc_eval_fleet.py!
    assert eval_tags_invoked == ["frozen_dev_anchor", "armD_varlen_bptt8"]
    for halted_id in ("A", "B", "C"):
        assert rep["arms"][halted_id]["halted"] is True
        assert rep["arms"][halted_id]["status"] == "halted"
        assert rep["arms"][halted_id]["eval_skipped"] is True
        assert rep["arms"][halted_id]["eval"]["n_games"] == 0
    assert rep["arms"]["D"]["halted"] is False
    assert rep["arms"]["D"]["status"] == "completed"
    assert rep["arms"]["D"]["eval_skipped"] is False
    assert rep["arms"]["D"]["eval"]["n_games"] == 2
    assert rep["selection"]["halted_arms"] == ["A", "B", "C"]
    assert rep["selection"]["winner_by_dollar_efficiency"] == "D"
    md = fac.render_factorial_markdown(rep)
    assert "HALTED (status=budget_halted)" in md
    assert "HALTED (status=HALTED_ROLLBACK_CIRCUIT_BREAKER)" in md
    assert "incomplete_zero_updates" in md


def test_p0_4_eval_receipt_verification_and_post_training_stale_eval_rejection(tmp_path: Path) -> None:
    """Verified eval_receipt.json enforcement + post-training eval_done recomputation on --resume."""
    good_sha = "a" * 64
    wrong_sha = "b" * 64

    # 1. eval_receipt.json passes when ok=True, cp_leak=0, matching sha, and total_games >= expected
    d_good = tmp_path / "good_receipt"
    d_good.mkdir()
    (d_good / "eval_receipt.json").write_text(
        json.dumps(
            {
                "ok": True,
                "checkpoint_sha256": good_sha,
                "engine_sha256": "e" * 64,
                "total_games": 36,
                "seed_start": 940001,
                "n_seeds": 9,
                "map_counts": {"Pangaea.lua": 12, "Continents.lua": 12, "Archipelago.lua": 12},
                "cp_leak": 0,
            }
        ),
        encoding="utf-8",
    )
    assert fac.is_eval_complete(d_good, expected_eval_games=36, expected_checkpoint_sha256=good_sha) is True
    # Mismatched checkpoint_sha256 MUST be rejected even with legacy eval_summary.json present!
    (d_good / "eval_summary.json").write_text(json.dumps({"total_games": 36}), encoding="utf-8")
    assert fac.is_eval_complete(d_good, expected_eval_games=36, expected_checkpoint_sha256=wrong_sha) is False

    # 2. Receipt with ok=False or cp_leak > 0 MUST be rejected
    d_bad_ok = tmp_path / "bad_ok"
    d_bad_ok.mkdir()
    (d_bad_ok / "eval_receipt.json").write_text(
        json.dumps({"ok": False, "checkpoint_sha256": good_sha, "total_games": 36, "cp_leak": 0}),
        encoding="utf-8",
    )
    assert fac.is_eval_complete(d_bad_ok, expected_eval_games=36, expected_checkpoint_sha256=good_sha) is False

    d_leak = tmp_path / "bad_leak"
    d_leak.mkdir()
    (d_leak / "eval_receipt.json").write_text(
        json.dumps({"ok": True, "checkpoint_sha256": good_sha, "total_games": 36, "cp_leak": 1}),
        encoding="utf-8",
    )
    assert fac.is_eval_complete(d_leak, expected_eval_games=36, expected_checkpoint_sha256=good_sha) is False

    # Legacy eval_summary.json with cp_leak > 0 MUST also be rejected
    d_legacy_leak = tmp_path / "legacy_leak"
    d_legacy_leak.mkdir()
    (d_legacy_leak / "eval_summary.json").write_text(
        json.dumps({"n_games": 36, "promotion_gate": {"checks": {"cp_leak_zero": False}}}),
        encoding="utf-8",
    )
    assert fac.is_eval_complete(d_legacy_leak, expected_eval_games=36) is False

    # 3. Live --resume integration: Arm A has stale pre-existing eval_summary.json BEFORE retraining;
    #    retraining produces a new checkpoint so eval_done MUST be recomputed AFTER training and re-run eval!
    anchor = tmp_path / "anchor.cvfc"
    anchor.write_bytes(b"ANCHOR_POST_TRAIN_EVAL")
    out_dir = tmp_path / "resume_stale"
    eval_root = out_dir / "eval"
    train_root = out_dir / "train"

    def _rows(n: int) -> List[Dict[str, Any]]:
        return [
            {
                "arm": "challenger",
                "rc": 0,
                "difficulty": "prince",
                "map": "Pangaea.lua",
                "seed": 940001 + i,
                "official_win": True,
                "non_time_win": True,
                "time_win": False,
                "cap_lost": False,
                "t200_sci": 140.0,
                "bankrupt_turns": 1.0,
                "cp_leak": 0,
            }
            for i in range(n)
        ]

    # Pre-seed complete anchor eval + stale Arm A eval_summary.json while Arm A training is NOT done
    (eval_root / "frozen_dev_anchor").mkdir(parents=True, exist_ok=True)
    (eval_root / "frozen_dev_anchor" / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in _rows(2)) + "\n", encoding="utf-8"
    )
    (eval_root / "frozen_dev_anchor" / "eval_summary.json").write_text(
        json.dumps({"n_games": 2, "wall_s": 5.0}), encoding="utf-8"
    )
    (eval_root / "armA_L64_bptt1").mkdir(parents=True, exist_ok=True)
    (eval_root / "armA_L64_bptt1" / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in _rows(2)) + "\n", encoding="utf-8"
    )
    (eval_root / "armA_L64_bptt1" / "eval_summary.json").write_text(
        json.dumps({"n_games": 2, "wall_s": 5.0}), encoding="utf-8"
    )

    eval_tags_ran: List[str] = []

    def runner(cmd: List[str]) -> int:
        if any(str(tok).endswith("fc_online_rl.py") for tok in cmd):
            arm_name = cmd[cmd.index("--lineage-id") + 1]
            wd = Path(cmd[cmd.index("--work-dir") + 1])
            (wd / "checkpoints").mkdir(parents=True, exist_ok=True)
            ckpt = wd / "checkpoints" / "pi_0001.cvfc"
            ckpt.write_bytes(f"NEW_CKPT_{arm_name}".encode("utf-8"))
            (wd / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "iteration": 1,
                        "accepted_updates": 1,
                        "rollbacks": 0,
                        "current_cvfc": str(ckpt),
                        "history": [{"iteration": 1, "telemetry": {"decisions": 10_000, "games_completed": 8}}],
                    }
                ),
                encoding="utf-8",
            )
            return 0
        if any(str(tok).endswith("fc_eval_fleet.py") for tok in cmd):
            tag = cmd[cmd.index("--tag") + 1]
            eval_tags_ran.append(tag)
            od = Path(cmd[cmd.index("--out-dir") + 1])
            od.mkdir(parents=True, exist_ok=True)
            (od / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in _rows(2)) + "\n", encoding="utf-8"
            )
            (od / "eval_summary.json").write_text(
                json.dumps({"tag": tag, "n_games": 2, "wall_s": 8.0}), encoding="utf-8"
            )
            return 0
        raise AssertionError(f"Unexpected cmd: {cmd}")

    cfg = fac.SharedFactorialConfig(
        frozen_anchor_cvfc=str(anchor),
        difficulties=("prince",),
        maps=("Pangaea.lua",),
        eval_seeds_per_cell=2,
        n_rl_iters=1,
        sample_budget_decisions=10_000,
        sample_budget_episodes=8,
        cpu_vms="civ5-rl-w1,civ5-rl-w2",
    )
    fac.run_factorial_2x2(
        cfg,
        out_dir=out_dir,
        dry_run=False,
        confirm_live_spend=True,
        command_runner=runner,
        parallel_arms=False,
    )
    # Arm A MUST have re-run eval after retraining (stale pre-train eval_summary.json rejected!)
    assert "armA_L64_bptt1" in eval_tags_ran
    assert "frozen_dev_anchor" not in eval_tags_ran


def test_p1_varlen_length_bucketed_minibatches_homogeneous_and_complete() -> None:
    """VarLen length-bucketed minibatching keeps homogeneous L buckets and visits every sample/chunk once."""
    torch = pytest.importorskip("torch")
    import fc_real_bnw_rl as bnw

    torch.manual_seed(42)
    # 1. BPTT=1 sample-level bucketing across all 4 buckets {64, 96, 128, 192}
    raw_lens = [50] * 17 + [64] * 13 + [80] * 11 + [120] * 9 + [175] * 7
    world_len_t = torch.tensor(raw_lens, dtype=torch.int64)
    train_idx_t = torch.arange(len(raw_lens), dtype=torch.long)
    batches = bnw.build_length_bucketed_minibatches(
        train_idx_t, world_len_t, l_world_stored=192, minibatch_size=8
    )
    seen: List[int] = []
    buckets_seen = set()
    for mb in batches:
        snapped = {bnw._snap_world_bucket(int(world_len_t[i].item()), 192) for i in mb.tolist()}
        assert len(snapped) == 1, f"Mixed world-length buckets inside minibatch: {snapped}"
        buckets_seen.update(snapped)
        seen.extend(mb.tolist())
    assert sorted(seen) == list(range(len(raw_lens)))
    assert buckets_seen == {64, 96, 128, 192}

    # 2. BPTT=8 chunk-level bucketing across episodes with different world lengths
    ep_ids: List[int] = []
    turns: List[int] = []
    wl_list: List[int] = []
    for ep_i, ep_len in enumerate([64, 64, 96, 96, 128, 128, 192, 192]):
        for t in range(16):
            for _d in range(2):
                ep_ids.append(ep_i)
                turns.append(t)
                wl_list.append(ep_len)
    n_tot = len(ep_ids)
    chunks = bnw.build_recurrent_turn_chunks(
        np.asarray(ep_ids, dtype=np.int64),
        np.asarray(turns, dtype=np.int64),
        np.arange(n_tot, dtype=np.int64),
        bptt_len=8,
        burn_in=4,
    )
    wl_np = np.asarray(wl_list, dtype=np.int64)
    cb = bnw.compute_bptt_chunk_world_buckets(chunks, wl_np, l_world_stored=192)
    assert cb is not None and cb.shape[0] == chunks["n_chunks"]
    bptt_batches = bnw.build_length_bucketed_bptt_minibatches(
        chunks["chunk_active_dec_counts"], cb, minibatch_size=32
    )
    seen_chunks: List[int] = []
    for mb_cids in bptt_batches:
        mb_buckets = {int(cb[cid]) for cid in mb_cids.tolist()}
        assert len(mb_buckets) == 1, f"Mixed BPTT chunk buckets inside minibatch: {mb_buckets}"
        seen_chunks.extend(mb_cids.tolist())
    assert sorted(seen_chunks) == list(range(chunks["n_chunks"]))


def test_referee_audit_discovers_arch_factorial_metrics_and_eval_jsonl(tmp_path: Path) -> None:
    """fc_referee_audit auto-discovery picks up runs/arch_factorial_*/train/*/iter_*/metrics.json and eval/*/eval_games.jsonl."""
    import fc_referee_audit as ref

    t_dir = tmp_path / "runs" / "arch_factorial_2x2_v1" / "train" / "armD_varlen_bptt8" / "iter_0001"
    t_dir.mkdir(parents=True)
    m_path = t_dir / "metrics.json"
    m_path.write_text(json.dumps({"bptt_len": 8, "cp_leak": 0}), encoding="utf-8")
    npz_path = t_dir / "batch.npz"
    np.savez(npz_path, returns=np.zeros((4,), dtype=np.float32))

    found_m, found_npz = ref._discover_latest_metrics_and_npz(tmp_path)
    assert found_m == m_path
    assert found_npz == npz_path

    e_dir = tmp_path / "runs" / "arch_factorial_2x2_v1" / "eval" / "armD_varlen_bptt8"
    e_dir.mkdir(parents=True)
    (e_dir / "eval_games.jsonl").write_text(
        json.dumps({"arm": "challenger", "seed": 940001, "cp_leak": 2, "engine_sha256": "abc123"}) + "\n",
        encoding="utf-8",
    )
    _findings, info = ref.audit_sealed_seeds_and_eval(tmp_path)
    assert info["eval_cp_leak_rows"] == 1

