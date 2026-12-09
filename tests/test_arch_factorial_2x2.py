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

    # 1. Verify corrected default binary paths under /home/guido/civ/runs/bin/
    cfg_def = fac.SharedFactorialConfig()
    assert cfg_def.binary_v25_3 == "/home/guido/civ/runs/bin/civ5-headless-fc-pure-v25_3-avx2"
    assert cfg_def.binary_v26_varlen == "/home/guido/civ/runs/bin/civ5-headless-fc-pure-v26_varlen-avx2"

    # 2. Verify CLI isolation flags (--cpu-vms, --gpu-vm, --v25-bin, --v26-bin, --bptt-k, --n-iters, --games-per-vm)
    anchor = tmp_path / "dev_anchor.cvfc"
    anchor.write_bytes(b"FROZEN_ANCHOR_CLI_TEST")
    out_dir = tmp_path / "cli_dry"
    rc = fac.main(
        [
            "--dry-run",
            "--anchor-cvfc", str(anchor),
            "--cpu-vms", "civ5-rl-w1,civ5-rl-w2",
            "--gpu-vm", "civ5-rl-gpu-v2",
            "--v25-bin", "/custom/bin/v25_3",
            "--v26-bin", "/custom/bin/v26_varlen",
            "--bptt-k", "16",
            "--n-iters", "3",
            "--games-per-vm", "24",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "factorial_summary.json").is_file()
    assert (out_dir / "FACTORIAL_REPORT.md").is_file()
    rep = json.loads((out_dir / "factorial_summary.json").read_text(encoding="utf-8"))

    # 3. Verify build_arm_train_command produces REAL fc_online_rl.py run flags
    parser = online_rl.build_arg_parser()
    for arm_id in ("A", "B", "C", "D"):
        t_cmd = rep["planned_commands"][arm_id]["train"]
        assert t_cmd[1].endswith("fc_online_rl.py")
        assert t_cmd[2] == "run"
        assert "--cpu-vms" in t_cmd and t_cmd[t_cmd.index("--cpu-vms") + 1] == "civ5-rl-w1,civ5-rl-w2"
        assert "--gpu-vm" in t_cmd and t_cmd[t_cmd.index("--gpu-vm") + 1] == "civ5-rl-gpu-v2"
        assert "--games-per-vm" in t_cmd and t_cmd[t_cmd.index("--games-per-vm") + 1] == "24"
        assert "--max-iterations" in t_cmd and t_cmd[t_cmd.index("--max-iterations") + 1] == "3"
        assert "--bptt-len" in t_cmd
        assert "--bptt-burn-in" in t_cmd
        assert "--work-dir" in t_cmd
        assert "--min-decisions-per-update" in t_cmd

        if arm_id in ("A", "C"):
            # Must parse cleanly through real fc_online_rl.py argparse!
            parsed = parser.parse_args(t_cmd[2:])
            assert parsed.cmd == "run"
            assert parsed.engine_profile == "v25_3"
            assert parsed.binary == "/custom/bin/v25_3"
            assert parsed.cpu_vms == "civ5-rl-w1,civ5-rl-w2"
            assert parsed.gpu_vm == "civ5-rl-gpu-v2"
            assert parsed.games_per_vm == 24
            assert parsed.max_iterations == 3
            assert parsed.bptt_len == (1 if arm_id == "A" else 16)
            assert parsed.bptt_burn_in == (0 if arm_id == "A" else 4)
        else:
            assert t_cmd[t_cmd.index("--engine-profile") + 1] == "v26_varlen"
            assert t_cmd[t_cmd.index("--binary") + 1] == "/custom/bin/v26_varlen"
            # Verify every other flag also parses cleanly through real fc_online_rl.py argparse
            patched = list(t_cmd[2:])
            patched[patched.index("v26_varlen")] = "v25_3"
            parsed = parser.parse_args(patched)
            assert parsed.bptt_len == (1 if arm_id == "B" else 16)
            assert parsed.bptt_burn_in == (0 if arm_id == "B" else 4)

    # 4. Verify build_arm_eval_command invokes fc_eval_fleet.py with verified flags + CIV5_FC_VARLEN_WORLD=1 on B & D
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
        assert "--vms" in e_cmd and e_cmd[e_cmd.index("--vms") + 1] == "2"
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
