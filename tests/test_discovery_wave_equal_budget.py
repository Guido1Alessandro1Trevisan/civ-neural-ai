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
        self.assertNotIn("torch", sys.modules, "Orchestrator & tests must not require PyTorch!")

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


if __name__ == "__main__":
    unittest.main()
