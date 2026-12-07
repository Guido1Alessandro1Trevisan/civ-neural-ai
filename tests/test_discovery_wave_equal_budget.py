#!/usr/bin/env python3
"""Unit tests for the Equal-Budget 2-Arm Discovery Wave Orchestrator.

Runs 100% locally with ZERO PyTorch (`torch`) and ZERO cloud VMs.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
import run_discovery_wave_equal_budget as dw  # noqa: E402


def _make_outcome(
    pos: dw.StartingPosition,
    *,
    plan_id: int,
    plan_name: str,
    won: bool = False,
    non_time_win: bool = False,
    official_ended: bool = True,
    victory_type: str = "NONE",
    alive: bool = True,
    capital_saved: bool = True,
    end_turn: int = 360,
    science: float = 200.0,
    bankrupt_turns: int = 10,
    vts_rank: int = 3,
    cp_leak: int = 0,
    fow_violations: int = 0,
    with_mock_decisions: bool = False,
) -> dw.PlanRolloutOutcome:
    decisions = None
    if with_mock_decisions:
        rng = np.random.default_rng(1000 + pos.seed + plan_id * 37)
        diff_id = dw.DIFFICULTY_TO_ID.get(pos.difficulty, 0)
        decisions = [
            dw.make_synthetic_decision_record(
                rng=rng,
                seed=pos.seed,
                turn=pos.fork_t + 3 * i,
                sub_id=(0, 1, 3, 6, 11)[i % 5],
                ret=(1.1 if non_time_win else (0.5 if won else -0.6)),
                diff_id=diff_id,
                k_cands=4,
                chosen_idx=(plan_id + i) % 4,
            )
            for i in range(6)
        ]
    return dw.PlanRolloutOutcome(
        save_id=pos.save_id,
        plan_id=plan_id,
        plan_name=plan_name,
        seed=pos.seed,
        difficulty=pos.difficulty,
        fork_t=pos.fork_t,
        end_turn=end_turn,
        official_ended=official_ended,
        won=won,
        non_time_win=non_time_win,
        victory_type=victory_type,
        alive=alive,
        capital_saved=capital_saved,
        science=science,
        bankrupt_turns=bankrupt_turns,
        vts_rank=vts_rank,
        cp_leak=cp_leak,
        fow_violations=fow_violations,
        mock_decisions=decisions,
    )


class TestDiscoveryWaveEqualBudget(unittest.TestCase):
    def test_zero_torch_imported(self) -> None:
        import subprocess
        # Check in a clean subprocess so combined pytest runs with PyTorch test files stay isolated.
        code = (
            f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
            "import run_discovery_wave_equal_budget; "
            "assert 'torch' not in sys.modules, 'Orchestrator must not import PyTorch!'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_seed_hygiene_blocks_898k_and_900k_overlap(self) -> None:
        clean = dw.validate_seed_disjointness(range(891001, 891031))
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["overlap_fresh_eval"], 0)
        self.assertEqual(clean["overlap_sealed_deity"], 0)

        with self.assertRaises(dw.SeedHygieneError):
            dw.validate_seed_disjointness([891001, 898005, 891003])

        with self.assertRaises(dw.SeedHygieneError):
            dw.validate_seed_disjointness([891001, 900012, 891003])

        with self.assertRaises(dw.SeedHygieneError):
            dw.build_fresh_turn0_eval_cmd(
                checkpoint="a.cvfc",
                champion="b.cvfc",
                tag="bad",
                out_dir="/tmp/bad",
                seed_start=900001,
                n_seeds=18,
            )

    def test_balanced_starting_pool_24_to_36_and_manifest_filtering(self) -> None:
        with self.assertRaises(ValueError):
            dw.build_balanced_starting_pool(n_maps=12)
        with self.assertRaises(ValueError):
            dw.build_balanced_starting_pool(n_maps=48)

        pool = dw.build_balanced_starting_pool(n_maps=30, seed_start=891001)
        self.assertEqual(len(pool), 30)
        seeds = {p.seed for p in pool}
        self.assertEqual(len(seeds), 30)
        self.assertTrue(seeds.isdisjoint(dw.FRESH_EVAL_SEEDS))
        self.assertTrue(seeds.isdisjoint(dw.SEALED_DEITY_SEEDS))

        summ = dw.summarize_starting_pool(pool)
        self.assertEqual(summ["by_bucket"]["winnable_close"], 10)
        self.assertEqual(summ["by_bucket"]["peaceful_macro"], 10)
        self.assertEqual(summ["by_bucket"]["threatened_defense"], 10)
        self.assertEqual(set(summ["by_inflection_offset"].keys()), {"T-30", "T-60", "T-100"})
        self.assertTrue({"prince", "king", "emperor", "deity"}.issubset(set(summ["by_difficulty"].keys())))

        # Verify manifest loader skips reserved 898k & 900k seeds automatically
        with tempfile.TemporaryDirectory() as td:
            man_path = Path(td) / "save_bank_manifest.json"
            man_payload = {
                "saves": [
                    {"tag": "bad_898k", "seed": 898001, "diff": "king", "save_t": 180, "horizon": "endgame"},
                    {"tag": "bad_900k", "seed": 900001, "diff": "deity", "save_t": 65, "horizon": "defense"},
                    {"tag": "good_k_close", "seed": 892001, "diff": "king", "save_t": 185, "horizon": "endgame"},
                    {"tag": "good_d_def", "seed": 892002, "diff": "deity", "save_t": 65, "horizon": "defense"},
                ]
            }
            man_path.write_text(json.dumps(man_payload), encoding="utf-8")
            pool2 = dw.build_balanced_starting_pool(n_maps=24, seed_start=892100, save_bank_manifest=man_path)
            s2 = {p.seed for p in pool2}
            self.assertIn(892001, s2)
            self.assertIn(892002, s2)
            self.assertNotIn(898001, s2)
            self.assertNotIn(900001, s2)

    def test_strict_outcome_hierarchy_non_time_gt_time_gt_survival(self) -> None:
        pos = dw.build_balanced_starting_pool(n_maps=6, allow_small_pool=True)[0]
        nt_slow = _make_outcome(
            pos, plan_id=0, plan_name="nt_slow", won=True, non_time_win=True,
            victory_type="SPACE", end_turn=355, bankrupt_turns=60, science=200.0,
        )
        time_vts1 = _make_outcome(
            pos, plan_id=1, plan_name="time_vts1", won=True, non_time_win=False,
            victory_type="TIME", end_turn=360, vts_rank=1, science=500.0, bankrupt_turns=0,
        )
        time_padded = _make_outcome(
            pos, plan_id=2, plan_name="time_padded", won=True, non_time_win=False,
            victory_type="TIME", end_turn=360, vts_rank=4, science=180.0, bankrupt_turns=30,
        )
        surv_cap = _make_outcome(
            pos, plan_id=3, plan_name="surv_cap", won=False, non_time_win=False,
            official_ended=False, victory_type="CUTOFF", alive=True, capital_saved=True,
            end_turn=360, science=450.0, bankrupt_turns=0, vts_rank=1,
        )
        surv_nocap = _make_outcome(
            pos, plan_id=4, plan_name="surv_nocap", won=False, non_time_win=False,
            official_ended=False, victory_type="CUTOFF", alive=True, capital_saved=False,
            end_turn=360, science=120.0, bankrupt_turns=25, vts_rank=5,
        )
        elim_late = _make_outcome(
            pos, plan_id=5, plan_name="elim_late", won=False, non_time_win=False,
            official_ended=True, victory_type="NONE", alive=False, capital_saved=False,
            end_turn=240, science=80.0, bankrupt_turns=20, vts_rank=6,
        )
        elim_early = _make_outcome(
            pos, plan_id=6, plan_name="elim_early", won=False, non_time_win=False,
            official_ended=True, victory_type="NONE", alive=False, capital_saved=False,
            end_turn=90, science=30.0, bankrupt_turns=20, vts_rank=6,
        )

        scores = [
            dw.compute_plan_outcome_score(x)
            for x in (nt_slow, time_vts1, time_padded, surv_cap, surv_nocap, elim_late, elim_early)
        ]
        for a, b in zip(scores, scores[1:]):
            self.assertGreater(a, b, f"Hierarchy broken: {scores}")

        self.assertEqual(dw.encode_official_outcome(nt_slow), dw.OUTCOME_OFFICIAL_NON_TIME_WIN)
        self.assertEqual(dw.encode_official_outcome(time_vts1), dw.OUTCOME_OFFICIAL_TIME_WIN)
        self.assertEqual(dw.encode_official_outcome(surv_cap), dw.OUTCOME_SURVIVED_LOSS)
        self.assertEqual(dw.encode_official_outcome(elim_early), dw.OUTCOME_ELIMINATED)

    def test_fow_plan_library_and_strict_env_guard(self) -> None:
        pos = dw.build_balanced_starting_pool(n_maps=6, allow_small_pool=True)[0]
        plans = dw.build_default_fow_plan_library(expand_k=6)
        self.assertEqual(len(plans), 6)
        self.assertEqual(sum(1 for p in plans if p.phase == 1), 2)
        self.assertEqual(sum(1 for p in plans if p.phase == 2), 4)

        env0 = plans[0].to_runtime_env(pos, base_checkpoint=dw.DEFAULT_ARM_D_CHECKPOINT, wave_seed=42)
        env1 = plans[1].to_runtime_env(pos, base_checkpoint=dw.DEFAULT_ARM_D_CHECKPOINT, wave_seed=42)
        self.assertEqual(env0["CIV5_FC_STRICT_AUDIT"], "1")
        self.assertEqual(env0["CIV5_FC_FEAT_SCHEMA"], "2")
        self.assertNotEqual(env0["CIV5_FC_SEED"], env1["CIV5_FC_SEED"])
        self.assertIn("CIV5_FC_MACRO_EPS", env1)

        bad_env = dict(env0)
        bad_env["CIV5_FC_TEACHER_MASK"] = "1"
        with self.assertRaises(dw.FoWIntegrityError):
            dw.verify_strict_fow_env(bad_env)

        bad_env2 = dict(env0)
        bad_env2["CIV5_FC_PROBE1_FORCE_MODE"] = "staff_sci"
        with self.assertRaises(dw.FoWIntegrityError):
            dw.verify_strict_fow_env(bad_env2)

    def test_two_plan_variance_gate_early_stop_step_earlier_and_expand(self) -> None:
        # Case 1: Unrecoverable save at fork_t=95 -> MUST STOP and emit T70, T45, T20!
        pos_unrec = dw.StartingPosition(
            save_id="deity_def_s891005_t95",
            seed=891005,
            map_name="Pangaea.lua",
            difficulty="deity",
            handicap="HANDICAP_DEITY",
            bucket="threatened_defense",
            fork_t=95,
            inflection_t=125,
            offset_before_inflection=30,
            group_id=500001,
        )
        p0_dead = _make_outcome(
            pos_unrec, plan_id=0, plan_name="p0", won=False, alive=False,
            capital_saved=False, end_turn=118, science=42.0, bankrupt_turns=10,
        )
        p1_dead = _make_outcome(
            pos_unrec, plan_id=1, plan_name="p1", won=False, alive=False,
            capital_saved=False, end_turn=120, science=44.0, bankrupt_turns=11,
        )
        dec_stop = dw.evaluate_two_plan_variance_gate(pos_unrec, p0_dead, p1_dead)
        self.assertFalse(dec_stop.expand)
        self.assertEqual(dec_stop.action, "stop_unrecoverable")
        self.assertEqual(dec_stop.step_earlier_candidates, (70, 45, 20))
        self.assertIn("step_earlier", dec_stop.replacement_recommendation)

        # Case 2: Unrecoverable save already too early (fork_t=30) -> recommend winnable Prince/King replacement
        pos_too_early = dw.StartingPosition(
            save_id="deity_def_s891006_t30",
            seed=891006,
            map_name="Pangaea.lua",
            difficulty="deity",
            handicap="HANDICAP_DEITY",
            bucket="threatened_defense",
            fork_t=30,
            inflection_t=60,
            offset_before_inflection=30,
            group_id=500002,
        )
        dec_early = dw.evaluate_two_plan_variance_gate(
            pos_too_early,
            _make_outcome(pos_too_early, plan_id=0, plan_name="p0", won=False, alive=False, capital_saved=False, end_turn=62),
            _make_outcome(pos_too_early, plan_id=1, plan_name="p1", won=False, alive=False, capital_saved=False, end_turn=64),
        )
        self.assertFalse(dec_early.expand)
        self.assertEqual(dec_early.step_earlier_candidates, ())
        self.assertEqual(dec_early.replacement_recommendation, "replace_with_winnable_prince_king")

        # Case 3: Contrastive save (Official Non-Time Win flip) -> MUST EXPAND!
        pos_win = dw.StartingPosition(
            save_id="king_close_s891007_t180",
            seed=891007,
            map_name="Continents.lua",
            difficulty="king",
            handicap="HANDICAP_KING",
            bucket="winnable_close",
            fork_t=180,
            inflection_t=240,
            offset_before_inflection=60,
            group_id=500003,
        )
        dec_exp = dw.evaluate_two_plan_variance_gate(
            pos_win,
            _make_outcome(pos_win, plan_id=0, plan_name="p0", won=False, non_time_win=False, victory_type="CUTOFF", alive=True),
            _make_outcome(pos_win, plan_id=1, plan_name="p1", won=True, non_time_win=True, victory_type="SPACE", end_turn=305),
        )
        self.assertTrue(dec_exp.expand)
        self.assertEqual(dec_exp.action, "expand_k")
        self.assertTrue(dec_exp.outcome_flip)
        self.assertTrue(dec_exp.official_non_time_flip)

        # Case 4: Leaky plan (`cp_leak > 0`) -> MUST DISQUALIFY!
        dec_leak = dw.evaluate_two_plan_variance_gate(
            pos_win,
            _make_outcome(pos_win, plan_id=0, plan_name="p0", won=False, cp_leak=0),
            _make_outcome(pos_win, plan_id=1, plan_name="p1", won=True, non_time_win=True, cp_leak=2),
        )
        self.assertFalse(dec_leak.expand)
        self.assertEqual(dec_leak.action, "disqualified_leak")

    def test_variance_gate_runner_blocks_k_expansion_on_unrecoverable_and_reuses_control_cache(self) -> None:
        pool = dw.build_balanced_starting_pool(n_maps=6, seed_start=893001, allow_small_pool=True)
        plans = dw.build_default_fow_plan_library(expand_k=6)
        cap = dw.EqualBudgetCap(max_arm_usd=5.0, max_arm_cpu_vm_minutes=300.0, max_arm_gpu_minutes=20.0, max_wave_total_usd=15.0)

        call_counts: Dict[str, int] = {}

        def _counting_exec(pos: dw.StartingPosition, plan: dw.FoWPlanProposal, env: Dict[str, str]) -> dw.PlanRolloutOutcome:
            call_counts[pos.save_id] = call_counts.get(pos.save_id, 0) + 1
            return dw.make_dry_run_plan_executor(wave_seed=42)(pos, plan, env)

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "ctrl_cache"
            ledger1 = dw.ArmBudgetLedger("arm2_run1", cap=cap)
            res1 = dw.run_arm2_variance_gated_plan_search(
                pool, plans, ledger1,
                executor=_counting_exec,
                base_checkpoint=dw.DEFAULT_ARM_D_CHECKPOINT,
                control_cache_dir=cache_dir,
                wave_seed=42,
            )
            # Every stopped save MUST have executed ONLY 2 plans (never 6!)
            stopped_ids = {d["save_id"] for d in res1["gate_decisions"] if not d["expand"]}
            expanded_ids = set(res1["expanded_save_ids"])
            self.assertGreater(len(stopped_ids), 0, "Expected at least one unrecoverable save to stop early")
            self.assertGreater(len(expanded_ids), 0, "Expected at least one contrastive save to expand")
            for sid in stopped_ids:
                self.assertEqual(call_counts[sid], 2, f"Unrecoverable save {sid} expanded past 2 plans!")
            for sid in expanded_ids:
                self.assertEqual(call_counts[sid], 6, f"Contrastive save {sid} should expand to K=6!")

            # Second run with same persistent control_cache_dir MUST hit disk cache for plan_0!
            ledger2 = dw.ArmBudgetLedger("arm2_run2", cap=cap)
            res2 = dw.run_arm2_variance_gated_plan_search(
                pool, plans, ledger2,
                executor=dw.make_dry_run_plan_executor(wave_seed=42),
                base_checkpoint=dw.DEFAULT_ARM_D_CHECKPOINT,
                control_cache_dir=cache_dir,
                wave_seed=42,
            )
            self.assertEqual(res2["control_cache_hits"], len(pool))
            self.assertLess(ledger2.search_cpu_vm_minutes, ledger1.search_cpu_vm_minutes)

    def test_equal_budget_ledger_enforcement_and_search_charging(self) -> None:
        cap = dw.EqualBudgetCap(max_arm_usd=1.00, max_arm_cpu_vm_minutes=90.0, max_arm_gpu_minutes=15.0, max_wave_total_usd=3.0)
        rates = dw.BudgetRates(cpu_spot_vm_usd_per_hr=0.50, gpu_a100_usd_per_hr=1.20)
        arm1 = dw.ArmBudgetLedger("arm1_baseline_recipe", cap=cap, rates=rates)
        arm2 = dw.ArmBudgetLedger("arm2_fow_plan_search", cap=cap, rates=rates)

        # Arm 1: 60 CPU VM-min ($0.50) + 10 GPU min ($0.20) = $0.70
        arm1.charge("cpu_rollout", "standard_rollouts", vm_minutes=60.0, n_games=90)
        arm1.charge("gpu_train", "ppo_update", vm_minutes=10.0)
        self.assertAlmostEqual(arm1.total_train_usd, 0.70, places=6)

        # Arm 2: 20 CPU rollout ($0.1667) + 40 search CPU ($0.3333) + 10 GPU ($0.20) = $0.70
        arm2.charge("cpu_rollout", "base_rollouts", vm_minutes=20.0, n_games=30)
        arm2.charge("search_cpu", "fow_plan_search", vm_minutes=40.0, n_games=60)
        arm2.charge("gpu_train", "ppo_cfrank_update", vm_minutes=10.0)
        self.assertAlmostEqual(arm2.total_train_usd, 0.70, places=6)
        self.assertAlmostEqual(arm2.search_cpu_usd, 40.0 * (0.50 / 60.0), places=6)

        audit = dw.verify_equal_budget_parity(arm1, arm2)
        self.assertTrue(audit["equal_budget_verified"])
        self.assertAlmostEqual(audit["arm2_search_cpu_usd_included"], arm2.search_cpu_usd, places=6)

        # Attempting to charge extra search CPU over Arm 2's $1.00 / 90m cap MUST raise BudgetExceededError!
        with self.assertRaises(dw.BudgetExceededError):
            arm2.charge("search_cpu", "extra_over_cap", vm_minutes=35.0)
        with self.assertRaises(dw.BudgetExceededError):
            arm2.charge("gpu_train", "extra_gpu_over_cap", vm_minutes=6.0)

    def test_npz_packaging_matches_fc_real_bnw_rl_schema_and_rejects_leaks(self) -> None:
        pool = dw.build_balanced_starting_pool(n_maps=6, seed_start=894001, allow_small_pool=True)
        pos0, pos1 = pool[0], pool[1]
        outcomes_by_save = {
            pos0.save_id: [
                _make_outcome(pos0, plan_id=0, plan_name="p0", won=False, non_time_win=False, alive=True, with_mock_decisions=True),
                _make_outcome(pos0, plan_id=1, plan_name="p1", won=True, non_time_win=True, victory_type="SPACE", end_turn=295, with_mock_decisions=True),
                _make_outcome(pos0, plan_id=2, plan_name="p2_leak", won=True, non_time_win=True, victory_type="SPACE", end_turn=250, cp_leak=1, with_mock_decisions=True),
            ],
            pos1.save_id: [
                _make_outcome(pos1, plan_id=0, plan_name="p0", won=False, alive=False, capital_saved=False, end_turn=140, with_mock_decisions=True),
                _make_outcome(pos1, plan_id=1, plan_name="p1", won=True, non_time_win=False, victory_type="TIME", end_turn=360, vts_rank=1, with_mock_decisions=True),
            ],
        }
        pairs, pstats = dw.harvest_contrastive_pairs({p.save_id: p for p in pool}, outcomes_by_save)
        self.assertEqual(pstats["disqualified_leak_trajectories"], 1)
        self.assertEqual(len(pairs), 2)
        for pr in pairs:
            self.assertTrue(pr.winner.is_clean_fow and pr.loser.is_clean_fow)
            self.assertNotEqual(pr.winner.plan_name, "p2_leak")

        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "arm2_cf_rank.npz"
            meta = dw.package_plan_pairs_to_rl_npz(pairs, npz_path, seed=42)
            self.assertGreater(meta["n_samples"], 0)
            self.assertEqual(meta["unique_decisions"], meta["n_samples"])
            self.assertGreater(meta["fraction_groups_with_outcome_flip"], 0.0)

            with np.load(npz_path) as z:
                expected_keys = {
                    "world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel_packed",
                    "mem_prev", "act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb", "cand_ptr",
                    "cand_rel_qr", "cand_mask", "chosen_idx", "old_logp", "returns", "map_w",
                    "seed", "turn", "diff_id", "cf_score", "cf_group_id", "official_outcome",
                    "decision_id", "save_turn", "plan_id",
                }
                self.assertTrue(expected_keys.issubset(set(z.files)))
                n = int(z["sub_id"].shape[0])
                # Every array MUST have exact leading dimension N for fc_real_bnw_rl.py concatenation!
                for k in expected_keys:
                    self.assertEqual(int(z[k].shape[0]), n, f"Key {k} has mismatched axis-0 length")
                self.assertEqual(z["world_feat"].shape, (n, bm.L_WORLD, bm.D_WORLD_IN))
                self.assertEqual(z["cf_score"].dtype, np.float32)
                self.assertEqual(z["cf_group_id"].dtype, np.int64)
                self.assertEqual(z["official_outcome"].dtype, np.int32)
                self.assertEqual(z["decision_id"].dtype, np.int64)

                # Verify direct compatibility with fc_real_bnw_rl.py diagnostic helpers!
                self.assertEqual(bnw_rl.count_unique_decisions(z), n)
                flip_f = bnw_rl.compute_outcome_flip_fraction(z["cf_group_id"], z["official_outcome"])
                self.assertGreater(flip_f, 0.0)

    def test_generated_cli_flags_match_real_codebase_parsers(self) -> None:
        # Extract real --flags defined in scripts/fc_real_bnw_rl.py and scripts/fc_eval_fleet.py
        rl_src = (SCRIPTS_DIR / "fc_real_bnw_rl.py").read_text(encoding="utf-8")
        eval_src = (SCRIPTS_DIR / "fc_eval_fleet.py").read_text(encoding="utf-8")
        rl_flags = set(re.findall(r't\.add_argument\(\s*"(--[a-z0-9-]+)"', rl_src))
        eval_flags = set(re.findall(r'ap\.add_argument\(\s*"(--[a-z0-9-]+)"', eval_src))

        cmd1 = dw.build_arm1_train_cmd(
            init_cvfc="init.cvfc", rl_batch="b1.npz", out_cvfc="o1.cvfc",
            metrics_json="m1.json", metrics_jsonl="m1.jsonl", seed=42, preserve_bank="pb.npz",
        )
        cmd2 = dw.build_arm2_train_cmd(
            init_cvfc="init.cvfc", rl_batch="b2.npz", out_cvfc="o2.cvfc",
            metrics_json="m2.json", metrics_jsonl="m2.jsonl", seed=42, preserve_bank="pb.npz",
        )
        for cmd in (cmd1, cmd2):
            used_flags = [tok for tok in cmd if tok.startswith("--")]
            unknown = [f for f in used_flags if f not in rl_flags]
            self.assertEqual(unknown, [], f"Unknown fc_real_bnw_rl.py train flags: {unknown}")
        self.assertIn("--cf-rank-coef", cmd2)
        self.assertIn("--adaptive-kl", cmd2)

        ev_cmd = dw.build_fresh_turn0_eval_cmd(
            checkpoint="o2.cvfc", champion="init.cvfc", tag="arm2", out_dir="/tmp/eval_arm2",
        )
        used_ev_flags = [tok for tok in ev_cmd if tok.startswith("--")]
        unknown_ev = [f for f in used_ev_flags if f not in eval_flags]
        self.assertEqual(unknown_ev, [], f"Unknown fc_eval_fleet.py flags: {unknown_ev}")
        self.assertIn("898001", ev_cmd)
        self.assertIn("18", ev_cmd)
        self.assertIn("0.0", ev_cmd)

    def test_paired_turn0_eval_and_mandatory_second_seed_replication(self) -> None:
        champ_rows: List[Dict[str, object]] = []
        cand_rows: List[Dict[str, object]] = []
        for i in range(18):
            seed = 898001 + i
            # Champion wins 6 non-time + 4 time + 8 unfinished cutoffs on King
            c_nt = i < 6
            c_tm = 6 <= i < 10
            champ_rows.append(
                {
                    "difficulty": "king", "seed": seed, "seat": 0, "rc": 0,
                    "official_ended": (c_nt or c_tm),
                    "official_win": (c_nt or c_tm),
                    "non_time_win": c_nt,
                    "victory_type": ("SPACE" if c_nt else ("TIME" if c_tm else "CUTOFF")),
                    "cp_leak": 0,
                }
            )
            # Challenger gains 8 fresh non-time wins (n01=8, n10=0) -> strongly significant!
            b_nt = i < 14
            b_tm = 14 <= i < 16
            cand_rows.append(
                {
                    "difficulty": "king", "seed": seed, "seat": 0, "rc": 0,
                    "official_ended": (b_nt or b_tm),
                    "official_win": (b_nt or b_tm),
                    "non_time_win": b_nt,
                    "victory_type": ("SPACE" if b_nt else ("TIME" if b_tm else "CUTOFF")),
                    "cp_leak": 0,
                }
            )

        ev1 = dw.analyze_paired_turn0_eval(cand_rows, champ_rows)
        self.assertTrue(ev1["cp_leak_zero"])
        self.assertEqual(ev1["non_time_n01"], 8)
        self.assertEqual(ev1["non_time_n10"], 0)
        self.assertEqual(ev1["challenger_official_non_time_wins"], 14)
        self.assertEqual(ev1["challenger_official_time_wins"], 2)
        self.assertEqual(ev1["challenger_unfinished_t360"], 2)
        self.assertTrue(ev1["holm_bonferroni_passed"])
        self.assertTrue(ev1["passed_single_seed_gate"])

        # Same seed must be rejected for replication!
        bad_same = dw.evaluate_replication_verdict(ev1, ev1, seed1=42, seed2=42)
        self.assertFalse(bad_same["confirmed_replicated_improvement"])

        # Independent second seed passing confirms promotion!
        ok_rep = dw.evaluate_replication_verdict(ev1, ev1, seed1=42, seed2=1042)
        self.assertTrue(ok_rep["confirmed_replicated_improvement"])
        self.assertEqual(ok_rep["verdict"], "CONFIRMED_PROMOTE")

        # Any cp_leak > 0 on seed 2 blocks promotion!
        leaked_cand = [dict(r) for r in cand_rows]
        leaked_cand[0]["cp_leak"] = 1
        ev_leak = dw.analyze_paired_turn0_eval(leaked_cand, champ_rows)
        self.assertFalse(ev_leak["cp_leak_zero"])
        self.assertFalse(ev_leak["passed_single_seed_gate"])
        blocked = dw.evaluate_replication_verdict(ev1, ev_leak, seed1=42, seed2=1042)
        self.assertFalse(blocked["confirmed_replicated_improvement"])

    def test_end_to_end_dry_run_cli_emits_plan_json_md_and_npz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = dw.main(
                [
                    "--dry-run",
                    "--out-dir", td,
                    "--n-maps", "24",
                    "--expand-k", "6",
                    "--seed", "77",
                    "--replication-seed", "1077",
                ]
            )
            self.assertEqual(rc, 0)
            p_json = Path(td) / "discovery_wave_plan.json"
            p_md = Path(td) / "discovery_wave_plan.md"
            p_npz = Path(td) / "arm2_cf_rank_seed77.npz"
            self.assertTrue(p_json.is_file())
            self.assertTrue(p_md.is_file())
            self.assertTrue(p_npz.is_file())

            plan = json.loads(p_json.read_text(encoding="utf-8"))
            self.assertTrue(plan["seed_hygiene"]["passed"])
            self.assertTrue(plan["equal_budget_audit"]["equal_budget_verified"])
            self.assertGreater(plan["arm2_variance_gate_summary"]["n_saves_stopped_early"], 0)
            self.assertGreater(plan["arm2_variance_gate_summary"]["n_saves_expanded"], 0)
            self.assertGreater(plan["arm2_variance_gate_summary"]["variance_gate_sims_saved"], 0)
            self.assertGreater(plan["arm2_cf_batch"]["n_samples"], 0)
            self.assertGreater(plan["arm2_cf_batch"]["fraction_groups_with_outcome_flip"], 0.0)
            self.assertTrue(plan["async_pipeline_dry_run"]["ok"])
            self.assertEqual(plan["second_seed_replication"]["replication_seed"], 1077)

    def test_king_science_backward_specs_verified_and_eval_jsonl(self) -> None:
        # 1. Default verified Turn-0 King Official Science wins:
        #    seed=810014 Continents T311 -> T281, T251, T221, T191
        #    seed=810004 Pangaea    T318 -> T288, T258, T228, T198
        base_specs = dw.build_king_science_backward_specs()
        self.assertEqual(len(base_specs), 8)
        by_seed: Dict[int, List[int]] = {}
        for sp in base_specs:
            by_seed.setdefault(sp.source_seed, []).append(sp.fork_t)
            pos = sp.to_starting_position()
            self.assertEqual(pos.bucket, "winnable_close")
            self.assertEqual(pos.inflection_t, sp.win_turn)
            self.assertEqual(pos.fork_t, sp.win_turn - sp.offset_before_win)
        self.assertEqual(by_seed[810014], [281, 251, 221, 191])
        self.assertEqual(by_seed[810004], [288, 258, 228, 198])

        # 2. Additional clean Official Non-Time wins discovered in eval_games.jsonl
        with tempfile.TemporaryDirectory() as td:
            jsonl_path = Path(td) / "eval_games.jsonl"
            rows = [
                # Valid additional clean Official Non-Time win (must be included: 4 specs)
                {
                    "difficulty": "king", "map": "Archipelago.lua", "seed": 810029,
                    "rc": 0, "cp_leak": 0, "official_ended": True, "official_win": True,
                    "non_time_win": True, "victory_type": "SPACE", "end_turn": 304,
                },
                # Official TIME win (must be IGNORED)
                {
                    "difficulty": "king", "map": "Pangaea.lua", "seed": 810030,
                    "rc": 0, "cp_leak": 0, "official_ended": True, "official_win": True,
                    "non_time_win": False, "victory_type": "TIME", "end_turn": 360,
                },
                # Leaky Non-Time win (cp_leak > 0 -> must be IGNORED)
                {
                    "difficulty": "king", "map": "Continents.lua", "seed": 810031,
                    "rc": 0, "cp_leak": 2, "official_ended": True, "official_win": True,
                    "non_time_win": True, "victory_type": "SPACE", "end_turn": 295,
                },
                # Reserved fresh eval 898k seed (must be IGNORED)
                {
                    "difficulty": "king", "map": "Pangaea.lua", "seed": 898003,
                    "rc": 0, "cp_leak": 0, "official_ended": True, "official_win": True,
                    "non_time_win": True, "victory_type": "SPACE", "end_turn": 300,
                },
                # Reserved sealed 900k seed (must be IGNORED)
                {
                    "difficulty": "deity", "map": "Pangaea.lua", "seed": 900005,
                    "rc": 0, "cp_leak": 0, "official_ended": True, "official_win": True,
                    "non_time_win": True, "victory_type": "DOMINATION", "end_turn": 270,
                },
                # Duplicate of verified 810014 (must NOT duplicate specs)
                {
                    "difficulty": "king", "map": "Continents.lua", "seed": 810014,
                    "rc": 0, "cp_leak": 0, "official_ended": True, "official_win": True,
                    "non_time_win": True, "victory_type": "SPACE", "end_turn": 311,
                },
            ]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            specs = dw.build_king_science_backward_specs(eval_games_jsonl=jsonl_path)
            self.assertEqual(len(specs), 12)  # 3 clean anchors x 4 offsets
            seeds_found = {s.source_seed for s in specs}
            self.assertEqual(seeds_found, {810014, 810004, 810029})
            s_810029 = [s.fork_t for s in specs if s.source_seed == 810029]
            self.assertEqual(s_810029, [274, 244, 214, 184])

    def test_coordinated_4way_plans_threatened_and_peaceful_identical_start(self) -> None:
        pos_threat = dw.StartingPosition(
            save_id="threat_king_s895001_t70",
            seed=895001,
            map_name="Pangaea.lua",
            difficulty="king",
            handicap="HANDICAP_KING",
            bucket="threatened_defense",
            fork_t=70,
            inflection_t=100,
            offset_before_inflection=30,
            group_id=610001,
        )
        pos_peace = dw.StartingPosition(
            save_id="peace_king_s895002_t120",
            seed=895002,
            map_name="Continents.lua",
            difficulty="king",
            handicap="HANDICAP_KING",
            bucket="peaceful_macro",
            fork_t=120,
            inflection_t=180,
            offset_before_inflection=60,
            group_id=610002,
        )

        # Requiring both regimes rejects single-regime input
        with self.assertRaises(ValueError):
            dw.build_coordinated_4way_plans([pos_threat], require_both_regimes=True)

        comps = dw.build_coordinated_4way_plans(
            [pos_threat, pos_peace],
            rng_seeds=(101, 202),
            require_both_regimes=True,
        )
        self.assertEqual(len(comps), 4)  # 2 positions x 2 RNG seeds
        regimes = {c.position_regime for c in comps}
        self.assertEqual(regimes, {"threatened", "peaceful"})

        pos_lookup = {pos_threat.save_id: pos_threat, pos_peace.save_id: pos_peace}
        for comp in comps:
            self.assertEqual(
                tuple(a.arm_name for a in comp.arms),
                ("ordinary", "buy_defender", "reposition_units", "buy_and_reposition"),
            )
            by_arm = comp.by_arm
            # All 4 arms share exact identical starting conditions
            sigs = {a.shared_start_signature for a in comp.arms}
            self.assertEqual(len(sigs), 1)
            self.assertEqual({a.fork_t for a in comp.arms}, {comp.fork_t})
            self.assertEqual({a.seed for a in comp.arms}, {comp.seed})
            self.assertEqual({a.rng_seed for a in comp.arms}, {comp.rng_seed})

            # Exact 2x2 factorial arm semantics
            self.assertFalse(by_arm["ordinary"].enable_defender_acquisition)
            self.assertFalse(by_arm["ordinary"].enable_unit_reposition)
            self.assertEqual(by_arm["ordinary"].proposal.temp, 0.0)
            self.assertEqual(by_arm["ordinary"].target_subsystems, ())

            self.assertTrue(by_arm["buy_defender"].enable_defender_acquisition)
            self.assertFalse(by_arm["buy_defender"].enable_unit_reposition)
            self.assertEqual(by_arm["buy_defender"].target_subsystems, (1, 3))

            self.assertFalse(by_arm["reposition_units"].enable_defender_acquisition)
            self.assertTrue(by_arm["reposition_units"].enable_unit_reposition)
            self.assertEqual(by_arm["reposition_units"].target_subsystems, (10, 11))

            self.assertTrue(by_arm["buy_and_reposition"].enable_defender_acquisition)
            self.assertTrue(by_arm["buy_and_reposition"].enable_unit_reposition)
            self.assertEqual(by_arm["buy_and_reposition"].target_subsystems, (1, 3, 10, 11))

            # Every arm emits strict FoW runtime env passing verify_strict_fow_env
            pos_obj = pos_lookup[comp.save_id]
            envs = [a.to_runtime_env(pos_obj) for a in comp.arms]
            for env in envs:
                dw.verify_strict_fow_env(env)
                self.assertEqual(env["CIV5_FC_STRICT_AUDIT"], "1")
                self.assertEqual(env["CIV5_FC_FEAT_SCHEMA"], "2")

    def test_repeatability_gate_rejects_flukes_and_separates_saved_capital_from_win_flip(self) -> None:
        pos_m1_a = dw.StartingPosition(
            save_id="king_cont_810014_t251", seed=810014, map_name="Continents.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="winnable_close",
            fork_t=251, inflection_t=311, offset_before_inflection=60, group_id=710001,
        )
        pos_m1_b = dw.StartingPosition(
            save_id="king_cont_810014_t281", seed=810014, map_name="Continents.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="winnable_close",
            fork_t=281, inflection_t=311, offset_before_inflection=30, group_id=710002,
        )
        pos_m2 = dw.StartingPosition(
            save_id="king_pang_810004_t258", seed=810004, map_name="Pangaea.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="winnable_close",
            fork_t=258, inflection_t=318, offset_before_inflection=60, group_id=710003,
        )
        pos_def1 = dw.StartingPosition(
            save_id="threat_emp_895101_t65", seed=895101, map_name="Pangaea.lua",
            difficulty="emperor", handicap="HANDICAP_EMPEROR", bucket="threatened_defense",
            fork_t=65, inflection_t=95, offset_before_inflection=30, group_id=710004,
        )
        pos_def2 = dw.StartingPosition(
            save_id="threat_emp_895102_t65", seed=895102, map_name="Continents.lua",
            difficulty="emperor", handicap="HANDICAP_EMPEROR", bucket="threatened_defense",
            fork_t=65, inflection_t=95, offset_before_inflection=30, group_id=710005,
        )

        # 1. Single-seed fluke (even with duplicate rng_seed=11 repeated!) -> MUST BE REJECTED
        fluke_trials = [
            dw.RepeatabilityTrial(
                decision_label="fluke_plan", save_id=pos_m1_a.save_id,
                difficulty="king", map_name="Continents.lua", map_seed=810014,
                rng_seed=11, position_regime="winnable_close",
                control=_make_outcome(pos_m1_a, plan_id=0, plan_name="ordinary", won=False, alive=True),
                candidate=_make_outcome(pos_m1_a, plan_id=1, plan_name="fluke_plan", won=True, non_time_win=True, victory_type="SPACE", end_turn=305),
            ),
            # Duplicate identical rng_seed=11 must NOT fake a second fresh RNG seed!
            dw.RepeatabilityTrial(
                decision_label="fluke_plan", save_id=pos_m1_a.save_id,
                difficulty="king", map_name="Continents.lua", map_seed=810014,
                rng_seed=11, position_regime="winnable_close",
                control=_make_outcome(pos_m1_a, plan_id=0, plan_name="ordinary", won=False, alive=True),
                candidate=_make_outcome(pos_m1_a, plan_id=1, plan_name="fluke_plan", won=True, non_time_win=True, victory_type="SPACE", end_turn=305),
            ),
        ]
        rep_fluke = dw.verify_plan_repeatability(fluke_trials)
        self.assertEqual(rep_fluke["duplicate_rng_trials_skipped"], 1)
        self.assertEqual(rep_fluke["admitted_save_keys"], [])
        self.assertEqual(rep_fluke["n_independent_maps_with_reliable_outcome_flip"], 0)
        self.assertTrue(
            any("insufficient_fresh_rng_seeds" in r for r in rep_fluke["rejected_save_keys"][0]["reasons"])
        )

        # 2. Two forks on the SAME map (810014) across 2 fresh RNG seeds -> still only 1 independent map -> REJECTED!
        same_map_trials = []
        for pos_fork in (pos_m1_a, pos_m1_b):
            for rs in (101, 202):
                same_map_trials.append(
                    dw.RepeatabilityTrial(
                        decision_label="single_map_plan", save_id=pos_fork.save_id,
                        difficulty="king", map_name="Continents.lua", map_seed=810014,
                        rng_seed=rs, position_regime="winnable_close",
                        control=_make_outcome(pos_fork, plan_id=0, plan_name="ordinary", won=False, alive=True),
                        candidate=_make_outcome(pos_fork, plan_id=1, plan_name="single_map_plan", won=True, non_time_win=True, victory_type="SPACE", end_turn=308),
                    )
                )
        rep_same_map = dw.verify_plan_repeatability(same_map_trials)
        self.assertEqual(rep_same_map["admitted_save_keys"], [])
        self.assertEqual(rep_same_map["decision_reports"]["single_map_plan"]["n_independent_maps_win_flip"], 1)
        self.assertFalse(rep_same_map["decision_reports"]["single_map_plan"]["passed_official_win_flip_gate"])

        # 3. Both plans LOSE, candidate saves capital on 2 independent maps x 2 fresh RNG seeds:
        #    MUST be logged as survival_evidence with win_comparison == "tie", NEVER counted as official win flip!
        surv_trials = []
        for pos_d in (pos_def1, pos_def2):
            for rs in (301, 402):
                tr = dw.RepeatabilityTrial(
                    decision_label="reposition_units", save_id=pos_d.save_id,
                    difficulty=pos_d.difficulty, map_name=pos_d.map_name, map_seed=pos_d.seed,
                    rng_seed=rs, position_regime="threatened",
                    control=_make_outcome(pos_d, plan_id=0, plan_name="ordinary", won=False, alive=False, capital_saved=False, end_turn=92),
                    candidate=_make_outcome(pos_d, plan_id=2, plan_name="reposition_units", won=False, alive=True, capital_saved=True, end_turn=360),
                )
                cls = dw.classify_matched_trial(tr)
                self.assertEqual(cls["win_comparison"], "tie")
                self.assertFalse(cls["official_win_flip"])
                self.assertFalse(cls["counted_as_official_win_flip"])
                self.assertEqual(cls["survival_evidence"], "capital_saved_gain")
                self.assertTrue(cls["saved_capital_improved"])
                surv_trials.append(tr)

        rep_surv = dw.verify_plan_repeatability(surv_trials)
        self.assertEqual(rep_surv["n_independent_maps_with_reliable_outcome_flip"], 0)
        self.assertEqual(rep_surv["n_independent_maps_with_reliable_survival_evidence"], 2)
        self.assertEqual(len(rep_surv["survival_evidence_log"]), 2)
        for ev in rep_surv["survival_evidence_log"]:
            self.assertEqual(ev["win_comparison"], "tie")
            self.assertFalse(ev["counted_as_official_win_flip"])
            self.assertEqual(ev["evidence_type"], "survival_evidence")

        # 4. True repeatable official win flip across 2 independent maps x 2 fresh RNG seeds -> ADMITTED!
        good_trials = []
        for pos_w in (pos_m1_a, pos_m2):
            for rs in (501, 602):
                good_trials.append(
                    dw.RepeatabilityTrial(
                        decision_label="buy_and_reposition", save_id=pos_w.save_id,
                        difficulty=pos_w.difficulty, map_name=pos_w.map_name, map_seed=pos_w.seed,
                        rng_seed=rs, position_regime="winnable_close",
                        control=_make_outcome(pos_w, plan_id=0, plan_name="ordinary", won=False, alive=True, with_mock_decisions=True),
                        candidate=_make_outcome(pos_w, plan_id=3, plan_name="buy_and_reposition", won=True, non_time_win=True, victory_type="SPACE", end_turn=305, with_mock_decisions=True),
                    )
                )
        rep_good = dw.verify_plan_repeatability(good_trials + fluke_trials)
        self.assertEqual(rep_good["n_independent_maps_with_reliable_outcome_flip"], 2)
        self.assertEqual(len(rep_good["admitted_win_flip_save_keys"]), 2)
        self.assertTrue(rep_good["decision_reports"]["buy_and_reposition"]["passed_official_win_flip_gate"])

        # Verify filter_pairs_by_repeatability admits ONLY verified pairs and blocks flukes
        all_pos = {pos_m1_a.save_id: pos_m1_a, pos_m2.save_id: pos_m2}
        raw_pairs, _ = dw.harvest_contrastive_pairs(
            all_pos,
            {
                pos_m1_a.save_id: [
                    good_trials[0].control,
                    good_trials[0].candidate,
                    fluke_trials[0].candidate,
                ],
                pos_m2.save_id: [good_trials[2].control, good_trials[2].candidate],
            },
        )
        kept, blocked = dw.filter_pairs_by_repeatability(raw_pairs, rep_good)
        self.assertTrue(all(p.winner.plan_name == "buy_and_reposition" for p in kept))
        self.assertGreaterEqual(len(kept), 2)
        self.assertTrue(any(p.winner.plan_name == "fluke_plan" for p in blocked))

    def test_summarize_helped_vs_wasteful_flags_peaceful_waste(self) -> None:
        pos_t1 = dw.StartingPosition(
            save_id="t_king_896001_t65", seed=896001, map_name="Pangaea.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="threatened_defense",
            fork_t=65, inflection_t=95, offset_before_inflection=30, group_id=720001,
        )
        pos_t2 = dw.StartingPosition(
            save_id="t_king_896002_t65", seed=896002, map_name="Continents.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="threatened_defense",
            fork_t=65, inflection_t=95, offset_before_inflection=30, group_id=720002,
        )
        pos_p1 = dw.StartingPosition(
            save_id="p_king_896003_t120", seed=896003, map_name="Archipelago.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="peaceful_macro",
            fork_t=120, inflection_t=180, offset_before_inflection=60, group_id=720003,
        )
        pos_p2 = dw.StartingPosition(
            save_id="p_king_896004_t120", seed=896004, map_name="Pangaea.lua",
            difficulty="king", handicap="HANDICAP_KING", bucket="peaceful_macro",
            fork_t=120, inflection_t=180, offset_before_inflection=60, group_id=720004,
        )

        trials: List[dw.RepeatabilityTrial] = []
        # 1. `buy_and_reposition`: flips 2 independent threatened maps to Official Non-Time Wins
        for pos_t in (pos_t1, pos_t2):
            for rs in (11, 22):
                trials.append(
                    dw.RepeatabilityTrial(
                        decision_label="buy_and_reposition", save_id=pos_t.save_id,
                        difficulty=pos_t.difficulty, map_name=pos_t.map_name, map_seed=pos_t.seed,
                        rng_seed=rs, position_regime="threatened",
                        control=_make_outcome(pos_t, plan_id=0, plan_name="ordinary", won=False, alive=False, capital_saved=False, end_turn=95),
                        candidate=_make_outcome(pos_t, plan_id=3, plan_name="buy_and_reposition", won=True, non_time_win=True, victory_type="SPACE", end_turn=312, science=380.0, bankrupt_turns=2),
                    )
                )
        # 2. The SAME `buy_and_reposition` decision hurts science, solvency, AND loses a win on peaceful maps!
        for pos_p in (pos_p1, pos_p2):
            for rs in (11, 22):
                trials.append(
                    dw.RepeatabilityTrial(
                        decision_label="buy_and_reposition", save_id=pos_p.save_id,
                        difficulty=pos_p.difficulty, map_name=pos_p.map_name, map_seed=pos_p.seed,
                        rng_seed=rs, position_regime="peaceful",
                        control=_make_outcome(pos_p, plan_id=0, plan_name="ordinary", won=True, non_time_win=True, victory_type="SPACE", end_turn=305, science=420.0, bankrupt_turns=1),
                        candidate=_make_outcome(pos_p, plan_id=3, plan_name="buy_and_reposition", won=False, non_time_win=False, victory_type="CUTOFF", alive=True, end_turn=360, science=340.0, bankrupt_turns=9),
                    )
                )
        # 3. `reposition_units`: reliably saves capital on 2 threatened maps (both lose -> win tie) & harmless on peaceful
        for pos_t in (pos_t1, pos_t2):
            for rs in (11, 22):
                trials.append(
                    dw.RepeatabilityTrial(
                        decision_label="reposition_units", save_id=pos_t.save_id,
                        difficulty=pos_t.difficulty, map_name=pos_t.map_name, map_seed=pos_t.seed,
                        rng_seed=rs, position_regime="threatened",
                        control=_make_outcome(pos_t, plan_id=0, plan_name="ordinary", won=False, alive=False, capital_saved=False, end_turn=95),
                        candidate=_make_outcome(pos_t, plan_id=2, plan_name="reposition_units", won=False, alive=True, capital_saved=True, end_turn=360, science=210.0, bankrupt_turns=8),
                    )
                )
        for rs in (11, 22):
            trials.append(
                dw.RepeatabilityTrial(
                    decision_label="reposition_units", save_id=pos_p1.save_id,
                    difficulty=pos_p1.difficulty, map_name=pos_p1.map_name, map_seed=pos_p1.seed,
                    rng_seed=rs, position_regime="peaceful",
                    control=_make_outcome(pos_p1, plan_id=0, plan_name="ordinary", won=True, non_time_win=True, victory_type="SPACE", end_turn=305, science=420.0, bankrupt_turns=1),
                    candidate=_make_outcome(pos_p1, plan_id=2, plan_name="reposition_units", won=True, non_time_win=True, victory_type="SPACE", end_turn=306, science=418.0, bankrupt_turns=1),
                )
            )

        summary = dw.summarize_helped_vs_wasteful(trials)
        self.assertEqual(summary["n_independent_maps_with_reliable_outcome_flip"], 2)
        self.assertEqual(summary["n_independent_maps_with_reliable_survival_evidence"], 2)

        helped_by_name = {d["decision_label"]: d for d in summary["reliably_helped_decisions"]}
        self.assertIn("buy_and_reposition", helped_by_name)
        self.assertEqual(helped_by_name["buy_and_reposition"]["evidence_type"], "official_win_flip")
        self.assertIn("reposition_units", helped_by_name)
        self.assertEqual(helped_by_name["reposition_units"]["evidence_type"], "survival_evidence")
        self.assertEqual(helped_by_name["reposition_units"]["n_independent_maps_win_flip"], 0)

        wasteful_by_name = {d["decision_label"]: d for d in summary["wasteful_decisions"]}
        self.assertIn("buy_and_reposition", wasteful_by_name)
        self.assertNotIn("reposition_units", wasteful_by_name)
        w_br = wasteful_by_name["buy_and_reposition"]
        self.assertTrue(w_br["also_helped_on_threatened"])
        self.assertTrue(w_br["also_reliably_helped"])
        self.assertEqual(w_br["n_peaceful_independent_maps_hurt"], 2)
        self.assertLess(w_br["mean_peaceful_science_delta"], -50.0)
        self.assertGreaterEqual(w_br["mean_peaceful_bankrupt_turns_delta"], 8.0)
        self.assertEqual(w_br["peaceful_win_losses"], 4)
        self.assertTrue({"hurt_science", "hurt_solvency", "lost_official_win"}.issubset(set(w_br["harm_reasons"])))

    def test_six_seat_fow_harvest_and_zero_map_leakage_split(self) -> None:
        # 1. Verify strict-FoW 6-seat runtime env
        sp_env = dw.build_six_seat_selfplay_env(checkpoint=dw.DEFAULT_ARM_D_CHECKPOINT, seed=897001)
        self.assertEqual(sp_env["CIV5_FC_RECORD_SEAT0_ONLY"], "0")
        self.assertEqual(sp_env["CIV5_FULL_CONTROL_MASK"], "63")
        self.assertEqual(sp_env["CIV5_FC_STRICT_AUDIT"], "1")

        # 2. Build 5 distinct maps with ALL 6 seats (0..5) AND multiple save forks per map!
        games = []
        map_specs = [
            ("king", "Pangaea.lua", 897001),
            ("king", "Continents.lua", 897002),
            ("king", "Archipelago.lua", 897003),
            ("emperor", "Pangaea.lua", 897004),
            ("prince", "Continents.lua", 897005),
        ]
        for diff, mp, mseed in map_specs:
            for fork_t in (0, 120, 180):
                seats_dict = {}
                for s_id in range(6):
                    seats_dict[s_id] = [
                        {
                            "turn": fork_t + 5,
                            "sub_id": 1,
                            "fow_view": {"fow_owner_seat": s_id, "visible_tiles": 42 + s_id},
                            "action": (s_id + fork_t) % 4,
                            "chosen_idx": (s_id + fork_t) % 4,
                            "old_logp": -1.1,
                            "ret": 0.25 if s_id == 0 else -0.10,
                        }
                    ]
                games.append(
                    {
                        "difficulty": diff,
                        "map_name": mp,
                        "map_seed": mseed,
                        "save_id": f"{diff}_{mseed}_t{fork_t}",
                        "fork_t": fork_t,
                        "cp_leak": 0,
                        "seats": seats_dict,
                    }
                )

        examples, stats = dw.extract_six_seat_fow_examples(games, require_all_six_seats=True)
        self.assertEqual(stats["n_distinct_maps"], 5)
        self.assertEqual(stats["n_examples"], 5 * 3 * 6)  # 5 maps x 3 forks x 6 seats = 90
        self.assertTrue(stats["all_six_seats_covered"])
        self.assertEqual(set(stats["by_seat"].keys()), {0, 1, 2, 3, 4, 5})
        for ex in examples:
            self.assertEqual(ex["fow_owner_seat"], ex["seat_id"])
            self.assertEqual(ex["fow_view"]["fow_owner_seat"], ex["seat_id"])
            self.assertEqual(ex["map_group_key"], (ex["difficulty"], ex["map_name"], ex["map_seed"]))

        # Cross-seat FoW view contamination MUST raise FoWIntegrityError!
        bad_fow_game = {
            "difficulty": "king", "map_name": "Pangaea.lua", "map_seed": 897099,
            "save_id": "bad_cross_seat", "fork_t": 0, "cp_leak": 0,
            "seats": {
                0: [{"turn": 5, "sub_id": 1, "fow_view": {"fow_owner_seat": 2}, "action": 0}],
            },
        }
        with self.assertRaises(dw.FoWIntegrityError):
            dw.extract_six_seat_fow_examples([bad_fow_game])

        # 3. Map-level train/eval split keeps ALL 6 seats AND ALL 3 forks of each map together!
        split = dw.split_map_groups_train_eval(examples, eval_fraction=0.20, seed=42)
        self.assertTrue(split["zero_map_leakage_verified"])
        self.assertEqual(split["n_train_maps"] + split["n_eval_maps"], 5)
        self.assertEqual(split["n_train_examples"] + split["n_eval_examples"], 90)
        self.assertTrue(set(split["train_map_groups"]).isdisjoint(set(split["eval_map_groups"])))

        # Every eval map must contain ALL 6 seats and ALL 3 forks (18 examples per map)
        for mkey in split["eval_map_groups"]:
            eval_for_m = [ex for ex in split["eval"] if ex["map_group_key"] == mkey]
            train_for_m = [ex for ex in split["train"] if ex["map_group_key"] == mkey]
            self.assertEqual(len(train_for_m), 0)
            self.assertEqual({ex["seat_id"] for ex in eval_for_m}, {0, 1, 2, 3, 4, 5})
            self.assertEqual({ex["fork_t"] for ex in eval_for_m}, {0, 120, 180})

        # 4. Any map leaking across train & eval (either another seat or another fork!) MUST raise MapLeakageError!
        leaked_train = list(split["train"]) + [split["eval"][0]]
        with self.assertRaises(dw.MapLeakageError):
            dw.verify_zero_map_leakage(leaked_train, split["eval"])

        with self.assertRaises(dw.MapLeakageError):
            dw.split_map_groups_train_eval(
                examples,
                train_map_groups=[("king", "Pangaea.lua", 897001)],
                eval_map_groups=[("king", "Pangaea.lua", 897001)],
            )

        # 5. Binary `.fct1` 6-seat parsing + cross-seat w_epoch FoW isolation guard
        with tempfile.TemporaryDirectory() as td:
            fct1_clean = Path(td) / "six_seat_clean.fct1"
            buf = bytearray()
            buf.extend(bm._HDR.pack(bm.FCT1_MAGIC, bm.FCT1_VERSION, bm.D_WORLD_IN, bm.D_CAND_IN, bm.FCT1_DTYPE_FP16, 0))
            for s_id in range(6):
                w_epoch = 100 + s_id
                # World frame for seat s_id
                buf.extend(bm._FTYPE.pack(bm.FCT1_FRAME_WORLD))
                buf.extend(bm._WMETA.pack(w_epoch, 10, s_id, 66, 42, 1, 1, 0, 0))
                buf.extend(np.zeros((bm.L_WORLD,), dtype=np.uint8).tobytes())
                mask_u8 = np.zeros((bm.L_WORLD,), dtype=np.uint8)
                mask_u8[0] = 1
                buf.extend(mask_u8.tobytes())
                buf.extend(np.zeros((bm.L_WORLD, 2), dtype="<i2").tobytes())
                buf.extend(np.zeros((bm._REL_PACKED_BYTES,), dtype=np.uint8).tobytes())
                buf.extend(np.full((1, bm.D_WORLD_IN), float(s_id + 1), dtype="<f2").tobytes())
                # Decision frame for seat s_id referencing its own w_epoch
                k = 3
                buf.extend(bm._FTYPE.pack(bm.FCT1_FRAME_DECISION))
                buf.extend(bm._DMETA.pack(10, s_id, 1, 0, 0, k, w_epoch, 0, 0, s_id % k, 0, -1.0986, 0.0))
                buf.extend(np.zeros((bm.D_ACT_IN,), dtype="<f2").tobytes())
                buf.extend(np.arange(k, dtype=np.uint8).tobytes())
                buf.extend(np.full((k,), -1, dtype=np.int8).tobytes())
                buf.extend(np.zeros((k, 2), dtype="<i2").tobytes())
                buf.extend(np.zeros((k, bm.D_CAND_IN), dtype="<f2").tobytes())
            fct1_clean.write_bytes(bytes(buf))

            ex_bin, st_bin = dw.extract_six_seat_fow_examples(
                [
                    {
                        "difficulty": "king", "map_name": "Continents.lua", "map_seed": 897100,
                        "save_id": "bin_sixseat", "fork_t": 0, "fct1_path": str(fct1_clean),
                    }
                ],
                require_all_six_seats=True,
            )
            self.assertEqual(st_bin["n_examples"], 6)
            self.assertTrue(st_bin["all_six_seats_covered"])
            for ex in ex_bin:
                s_i = ex["seat_id"]
                self.assertEqual(ex["fow_view"]["fow_owner_seat"], s_i)
                self.assertAlmostEqual(float(ex["fow_view"]["world_feat"][0, 0]), float(s_i + 1), places=2)

            # Now append a decision for seat 1 referencing seat 0's w_epoch=100 -> MUST raise FoWIntegrityError!
            fct1_leak = Path(td) / "six_seat_leak.fct1"
            buf_leak = bytearray(buf)
            k = 3
            buf_leak.extend(bm._FTYPE.pack(bm.FCT1_FRAME_DECISION))
            buf_leak.extend(bm._DMETA.pack(11, 1, 1, 0, 0, k, 100, 0, 0, 0, 0, -1.0986, 0.0))
            buf_leak.extend(np.zeros((bm.D_ACT_IN,), dtype="<f2").tobytes())
            buf_leak.extend(np.arange(k, dtype=np.uint8).tobytes())
            buf_leak.extend(np.full((k,), -1, dtype=np.int8).tobytes())
            buf_leak.extend(np.zeros((k, 2), dtype="<i2").tobytes())
            buf_leak.extend(np.zeros((k, bm.D_CAND_IN), dtype="<f2").tobytes())
            fct1_leak.write_bytes(bytes(buf_leak))
            with self.assertRaises(dw.FoWIntegrityError):
                dw.extract_six_seat_fow_examples(
                    [
                        {
                            "difficulty": "king", "map_name": "Continents.lua", "map_seed": 897101,
                            "save_id": "bin_sixseat_leak", "fork_t": 0, "fct1_path": str(fct1_leak),
                        }
                    ]
                )


if __name__ == "__main__":
    unittest.main()
