#!/usr/bin/env python3
"""Unit tests for Universal Counterfactual Engine (`scripts/fc_cf_engine.py`)
and Fresh CPU Profiler (`scripts/fc_cpu_profile_v21.py`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_cf_engine as cfe  # noqa: E402
import fc_cpu_profile_v21 as cpu_prof  # noqa: E402

EXAMPLE_MANIFEST = REPO_ROOT / "configs" / "cf_experiments" / "specialist_and_luxury_example.json"


def _make_sample_saves(n: int = 6, save_t: int = 120) -> List[cfe.SavePoint]:
    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    saves: List[cfe.SavePoint] = []
    for i in range(n):
        diff = "king" if i % 2 == 0 else "deity"
        saves.append(
            cfe.SavePoint(
                save_id=f"{diff}_s{897001 + i}_t{save_t}",
                save_path=None,
                seed=897001 + i,
                difficulty=diff,
                handicap="HANDICAP_KING" if diff == "king" else "HANDICAP_DEITY",
                map_name=maps[i % 3],
                save_t=save_t,
                horizon_tag="midgame",
            )
        )
    return saves


class TestManifestAndEnv(unittest.TestCase):
    def test_load_example_manifest(self) -> None:
        self.assertTrue(EXAMPLE_MANIFEST.is_file(), f"Missing {EXAMPLE_MANIFEST}")
        m = cfe.load_manifest(EXAMPLE_MANIFEST)
        self.assertEqual(m.name, "specialist_and_luxury_armD_v21")
        self.assertEqual(m.difficulties, ("king", "deity"))
        self.assertEqual(m.turns, 360)
        self.assertEqual(m.branching.initial, 2)
        self.assertEqual(m.branching.maximum, 16)
        self.assertTrue(m.branching.adaptive)
        self.assertTrue(m.branching.early_rejection)
        self.assertEqual(m.horizons, (10, 30, 60, "terminal"))
        self.assertTrue(m.paired_seeds)
        self.assertTrue(m.integrity.save_fork_parity)
        self.assertTrue(m.integrity.fog_of_war_check)
        self.assertTrue(m.integrity.separate_forced_probe_from_cp_leak)
        self.assertEqual(m.baseline_intervention.name, "baseline")
        self.assertGreaterEqual(len(m.candidate_interventions), 3)

    def test_manifest_validation_rejects_bad_configs(self) -> None:
        raw = json.loads(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))

        # Missing required key
        bad_missing = dict(raw)
        bad_missing.pop("horizons")
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_missing)

        # Duplicate intervention names
        bad_dup = dict(raw)
        bad_dup["interventions"] = [{"name": "baseline"}, {"name": "baseline"}]
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_dup)

        # Invalid difficulty
        bad_diff = dict(raw)
        bad_diff["difficulties"] = ["super_ultra_impossible"]
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_diff)

        # maximum < initial
        bad_br = dict(raw)
        bad_br["branching"] = {"initial": 8, "maximum": 4}
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_br)

        # Invalid horizon
        bad_h = dict(raw)
        bad_h["horizons"] = [10, -5]
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_h)

        # Invalid binary_hash format
        bad_hash = dict(raw)
        bad_hash["integrity"] = dict(raw["integrity"], binary_hash="not-a-sha256")
        with self.assertRaises(cfe.ManifestValidationError):
            cfe.validate_manifest_dict(bad_hash)

    def test_runtime_env_and_paired_seed_determinism(self) -> None:
        m = cfe.load_manifest(EXAMPLE_MANIFEST)
        sv = _make_sample_saves(1, save_t=125)[0]
        base_iv = m.baseline_intervention
        probe_iv = cfe.InterventionSpec(
            name="custom_hook",
            forced_probe=True,
            temperature=0.25,
            opp_weights="weights/opp.cvfc",
            subsystem_mask=0x3F,
            env={"CIV5_FC_PROBE1_FORCE_MODE": "staff_sci"},
        )
        fc_b, g_b = cfe.deterministic_pair_seeds(sv.seed, sv.save_t, 3, paired_seeds=True, intervention_name=base_iv.name)
        fc_p, g_p = cfe.deterministic_pair_seeds(sv.seed, sv.save_t, 3, paired_seeds=True, intervention_name=probe_iv.name)
        self.assertEqual(fc_b, fc_p)
        self.assertEqual(g_b, g_p)

        # Unpaired seeds differ across interventions
        fc_u1, _ = cfe.deterministic_pair_seeds(sv.seed, sv.save_t, 3, paired_seeds=False, intervention_name=base_iv.name)
        fc_u2, _ = cfe.deterministic_pair_seeds(sv.seed, sv.save_t, 3, paired_seeds=False, intervention_name=probe_iv.name)
        self.assertNotEqual(fc_u1, fc_u2)

        env = cfe.build_intervention_env(
            manifest=m,
            save=sv,
            intervention=probe_iv,
            branch_idx=0,
            fc_seed=fc_p,
            temperature=0.25,
            base_environ={"PATH": "/usr/bin", "CIV5_STALE_VAR": "should_be_stripped"},
        )
        self.assertNotIn("CIV5_STALE_VAR", env)
        self.assertEqual(env["CIV5_FC_STRICT_AUDIT"], "1")
        self.assertEqual(env["CIV5_FC_TEMP"], "0.2500")
        self.assertEqual(env["CIV5_FC_OPP_WEIGHTS"], "weights/opp.cvfc")
        self.assertEqual(env["CIV5_FC_SUBSYSTEM_MASK"], "0x3f")
        self.assertEqual(env["CIV5_FC_PROBE1_FORCE_MODE"], "staff_sci")
        self.assertEqual(env["CIV5_FC_PROBE_TURN"], "125")
        self.assertEqual(env["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_KING")


class TestSharedPrefixSavings(unittest.TestCase):
    def test_exact_shared_prefix_turn_savings(self) -> None:
        # 10 branches starting from save_t=120 running 30T to end_turn=150:
        #   turns_simulated = 10 * 30 = 300
        #   turns_without_prefix = 10 * 150 = 1500
        #   turns_saved = 1200, prefix_speedup_x = 5.0
        rows = [
            cfe.BranchResult(
                save_id=f"king_s{i}_t120",
                seed=897000 + i,
                map_name="Pangaea.lua",
                difficulty="king",
                save_t=120,
                intervention="baseline",
                is_baseline=True,
                forced_probe_arm=False,
                branch_idx=i % 2,
                rung=0,
                fc_seed=100 + i,
                game_seed=200 + i,
                end_turn=150,
            )
            for i in range(10)
        ]
        s = cfe.compute_shared_prefix_savings(rows)
        self.assertEqual(s["turns_simulated"], 300)
        self.assertEqual(s["turns_without_prefix"], 1500)
        self.assertEqual(s["turns_saved"], 1200)
        self.assertEqual(s["prefix_turns_reused"], 1200)
        self.assertAlmostEqual(s["prefix_speedup_x"], 5.0, places=3)

        # Turn-0 runs have 0 savings and 1.0x speedup
        t0_rows = [dataclasses.replace(r, save_t=0, end_turn=150) for r in rows[:4]]
        s0 = cfe.compute_shared_prefix_savings(t0_rows)
        self.assertEqual(s0["turns_simulated"], 600)
        self.assertEqual(s0["turns_without_prefix"], 600)
        self.assertEqual(s0["turns_saved"], 0)
        self.assertAlmostEqual(s0["prefix_speedup_x"], 1.0, places=3)


class TestAdaptiveBranchingAndIntegrity(unittest.TestCase):
    def test_adaptive_2_to_16_branching_and_early_rejection(self) -> None:
        raw = json.loads(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
        # Keep 1 baseline + 1 candidate intervention for crystal-clear rung accounting
        raw["interventions"] = [
            {"name": "baseline", "is_baseline": True, "forced_probe": False, "env": {"CIV5_FC_STRICT_AUDIT": "1"}},
            {"name": "specialist_staff_sci", "is_baseline": False, "forced_probe": True, "env": {"CIV5_FC_STRICT_AUDIT": "1", "CIV5_FC_PROBE1_FORCE_MODE": "staff_sci"}},
        ]
        raw["horizons"] = [30]
        raw["branching"] = {
            "initial": 2,
            "maximum": 16,
            "adaptive": True,
            "early_rejection": True,
            "expansion_factor": 2,
            "consequential_delta_threshold": 0.12,
            "early_reject_delta_threshold": 0.02,
            "early_reject_min_branches": 2,
            "temps": [0.0, 0.18, 0.28, 0.36],
        }
        manifest = cfe.validate_manifest_dict(raw)
        saves = _make_sample_saves(n=6, save_t=120)
        # Only 2 of 6 saves are consequential; the other 4 are clearly non-informative!
        conseq_ids = {saves[0].save_id, saves[3].save_id}

        engine = cfe.CounterfactualEngine(
            manifest,
            runner=cfe.make_dry_run_mock_runner(consequential_save_ids=conseq_ids),
            binary_sha256="a" * 64,
        )
        summary = engine.run(saves)

        adap = summary["adaptive_branching"]
        # Rungs must walk 2 -> 4 -> 8 -> 16!
        rung_targets = [r["target_branches"] for r in adap["rungs"]]
        self.assertEqual(rung_targets, [2, 4, 8, 16])
        self.assertEqual(adap["early_rejected_pairs"], 4)
        self.assertEqual(adap["expanded_to_max_pairs"], 2)

        # Total branches:
        #   4 non-informative saves * 2 branches * 2 arms = 16
        #   2 consequential saves   * 16 branches * 2 arms = 64
        #   Total = 80 vs naive max (6 * 2 * 16 = 192) -> 58.33% compute saved!
        self.assertEqual(adap["actual_branches_executed"], 80)
        self.assertEqual(adap["naive_max_branches"], 192)
        self.assertGreater(adap["adaptive_compute_saved_pct"], 50.0)

        # Verify per-map statuses and exact paired branch counts
        by_sid = {r["save_id"]: r for r in summary["paired_per_map"]}
        for sv in saves:
            row = by_sid[sv.save_id]
            if sv.save_id in conseq_ids:
                self.assertEqual(row["n_paired_branches"], 16)
                self.assertEqual(row["status"], "completed_max")
            else:
                self.assertEqual(row["n_paired_branches"], 2)
                self.assertEqual(row["status"], "early_rejected")

        # Shared-prefix speedup for T120 -> T150 should be >= 4.5x
        self.assertGreaterEqual(summary["prefix_savings"]["prefix_speedup_x"], 4.5)
        self.assertTrue(summary["integrity"]["integrity_passed"])
        self.assertEqual(summary["integrity"]["cp_leak_total"], 0)
        self.assertGreater(summary["integrity"]["forced_probe_actions_total"], 0)

    def test_forced_probe_vs_cp_leak_separation_and_parity(self) -> None:
        raw = json.loads(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
        raw["interventions"] = [
            {"name": "baseline", "is_baseline": True, "forced_probe": False, "env": {"CIV5_FC_STRICT_AUDIT": "1"}},
            {"name": "luxury_force_sell", "is_baseline": False, "forced_probe": True, "env": {"CIV5_FC_STRICT_AUDIT": "1"}},
        ]
        raw["branching"]["adaptive"] = False
        raw["branching"]["initial"] = 2
        manifest = cfe.validate_manifest_dict(raw)
        saves = _make_sample_saves(n=2, save_t=90)
        base_runner = cfe.make_dry_run_mock_runner(consequential_save_ids={saves[0].save_id})

        # Case 1: Clean probe (forced_probe_actions > 0, cp_leak == 0) -> PASS
        eng_clean = cfe.CounterfactualEngine(manifest, runner=base_runner, binary_sha256="b" * 64)
        s_clean = eng_clean.run(saves)
        self.assertTrue(s_clean["integrity"]["integrity_passed"])
        self.assertEqual(s_clean["integrity"]["cp_leak_total"], 0)
        self.assertGreater(s_clean["integrity"]["forced_probe_actions_total"], 0)
        self.assertTrue(s_clean["integrity"]["forced_probe_strictly_separated_from_cp_leak"])

        # Case 2: Actual cp_leak > 0 -> FAIL even on a forced probe arm
        def leaky_runner(tasks: Sequence[cfe.BranchTask]) -> List[cfe.BranchResult]:
            res = base_runner(tasks)
            for r in res:
                if r.intervention == "luxury_force_sell":
                    r.cp_leak = 2
            return res

        eng_leak = cfe.CounterfactualEngine(manifest, runner=leaky_runner, binary_sha256="b" * 64)
        s_leak = eng_leak.run(saves)
        self.assertFalse(s_leak["integrity"]["integrity_passed"])
        self.assertFalse(s_leak["integrity"]["cp_leak_zero"])
        self.assertGreater(s_leak["integrity"]["cp_leak_total"], 0)

        # Case 3: Baseline arm illegally emits forced_probe_actions > 0 -> FAIL separation
        def dirty_baseline_runner(tasks: Sequence[cfe.BranchTask]) -> List[cfe.BranchResult]:
            res = base_runner(tasks)
            for r in res:
                if r.is_baseline:
                    r.forced_probe_actions = 1
            return res

        eng_dirty = cfe.CounterfactualEngine(manifest, runner=dirty_baseline_runner, binary_sha256="b" * 64)
        s_dirty = eng_dirty.run(saves)
        self.assertFalse(s_dirty["integrity"]["integrity_passed"])
        self.assertFalse(s_dirty["integrity"]["forced_probe_strictly_separated_from_cp_leak"])

        # Case 4: Broken save_fork_parity (corrupted fc_seed) & FoW violation -> FAIL
        def bad_parity_runner(tasks: Sequence[cfe.BranchTask]) -> List[cfe.BranchResult]:
            res = base_runner(tasks)
            for r in res:
                if not r.is_baseline:
                    r.fc_seed += 999
                    r.fow_violations = 1
            return res

        eng_par = cfe.CounterfactualEngine(manifest, runner=bad_parity_runner, binary_sha256="b" * 64)
        s_par = eng_par.run(saves)
        self.assertFalse(s_par["integrity"]["integrity_passed"])
        self.assertGreater(s_par["integrity"]["save_fork_parity_violations"], 0)
        self.assertGreater(s_par["integrity"]["fow_violations_total"], 0)

    def test_sha256_binary_integrity_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "civ5-headless-fc-pure-v21-avx2"
            payload = b"CIV5-V21-BINARY-TEST-PAYLOAD"
            fake_bin.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()
            self.assertEqual(cfe.compute_file_sha256(fake_bin), expected_sha)

            # Matching pinned SHA256 passes
            raw = json.loads(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
            raw["binary"] = str(fake_bin)
            raw["branching"]["adaptive"] = False
            raw["branching"]["initial"] = 1
            raw["integrity"]["binary_hash"] = expected_sha
            m_ok = cfe.validate_manifest_dict(raw)
            eng_ok = cfe.CounterfactualEngine(m_ok, runner=cfe.make_dry_run_mock_runner())
            summary = eng_ok.run(_make_sample_saves(1, save_t=100))
            self.assertEqual(summary["integrity"]["binary_hash"]["mode"], "pinned_strict")
            self.assertEqual(summary["integrity"]["binary_hash"]["actual"], expected_sha)
            self.assertTrue(summary["integrity"]["binary_hash"]["verified"])

            # Mismatched pinned SHA256 raises IntegrityError
            raw["integrity"]["binary_hash"] = "0" * 64
            m_bad = cfe.validate_manifest_dict(raw)
            eng_bad = cfe.CounterfactualEngine(m_bad, runner=cfe.make_dry_run_mock_runner())
            with self.assertRaises(cfe.IntegrityError):
                eng_bad.run(_make_sample_saves(1, save_t=100))

    def test_cli_dry_run_writes_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "cf_out"
            rc = cfe.main(
                [
                    "--manifest", str(EXAMPLE_MANIFEST),
                    "--out-dir", str(out_dir),
                    "--max-saves", "4",
                    "--dry-run",
                    "--strict-integrity",
                ]
            )
            self.assertEqual(rc, 0)
            for fname in ("cf_manifest_resolved.json", "cf_branches.jsonl", "cf_summary.json", "cf_report.md"):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing artifact {fname}")
                self.assertGreater(p.stat().st_size, 0)
            summ = json.loads((out_dir / "cf_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summ["integrity"]["integrity_passed"])
            self.assertGreater(summ["prefix_savings"]["prefix_speedup_x"], 1.0)


class TestCPUProfilerV21(unittest.TestCase):
    def test_symbol_categorization_disambiguation(self) -> None:
        cases: Dict[str, str] = {
            "CvAStar::GeneratePath(int, int, int, int, int)": cpu_prof.CAT_PATHFINDING,
            "CvAStar::StepValid(CvAStarNode*, CvAStarNode*)": cpu_prof.CAT_PATHFINDING,
            "CvTacticalAI::ProcessDominanceZones()": cpu_prof.CAT_LEGACY_AI,
            "CvHomelandAI::ExecuteMovesToSafestPlot()": cpu_prof.CAT_LEGACY_AI,
            "CvDangerPlots::UpdateDangerSingleUnit(CvUnit const*)": cpu_prof.CAT_LEGACY_AI,
            "CivFCNet::PureCivFormer::Forward(float const*, float*)": cpu_prof.CAT_NEURAL,
            "FullControlNetRuntime::ScoreForFullControl(...)": cpu_prof.CAT_NEURAL,
            "avx2_gemv_128(float const*, float const*, float*)": cpu_prof.CAT_NEURAL,
            "CivFCNet::ExtractWorldTokens64(CvPlayer&, WorldSnapshot&)": cpu_prof.CAT_FEATURES,
            "CivFullControlUnits::BuildCandidates(CvUnit*)": cpu_prof.CAT_FEATURES,
            "sqlite3VdbeExec": cpu_prof.CAT_STARTUP_SQLITE,
            "CvGame::read(FDataStream&)": cpu_prof.CAT_STARTUP_SQLITE,
            "luaV_execute": cpu_prof.CAT_STARTUP_SQLITE,
            "CvCity::doTurn()": cpu_prof.CAT_OTHER,
        }
        for sym, expected_cat in cases.items():
            self.assertEqual(cpu_prof.categorize_symbol(sym), expected_cat, f"Failed for {sym}")

    def test_perf_two_column_and_csv_fallback_parsers(self) -> None:
        perf_two_col = """
# Children      Self  Command        Shared Object  Symbol
    52.00%    30.00%  civ5-headless  civ5-headless  [.] CvAStar::GeneratePath(int, int)
    40.00%    25.00%  civ5-headless  civ5-headless  [.] CvTacticalAI::Update()
    20.00%    15.00%  civ5-headless  civ5-headless  [.] CivFCNet::PureCivFormer::Forward()
    12.00%    10.00%  civ5-headless  civ5-headless  [.] CivFCNet::ExtractWorldTokens64()
    10.00%    10.00%  civ5-headless  civ5-headless  [.] sqlite3VdbeExec
    10.00%    10.00%  civ5-headless  civ5-headless  [.] CvPlot::updateYield()
"""
        parsed = cpu_prof.parse_perf_report(perf_two_col, wall_ms=10000.0)
        self.assertEqual(parsed["backend"], "perf")
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_PATHFINDING], 30.0, places=1)
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_LEGACY_AI], 25.0, places=1)
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_NEURAL], 15.0, places=1)
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_FEATURES], 10.0, places=1)
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_STARTUP_SQLITE], 10.0, places=1)
        self.assertAlmostEqual(parsed["category_pct"][cpu_prof.CAT_OTHER], 10.0, places=1)

        # `--profile` stdout fallback
        prof_stdout = "\n".join(
            [
                "[PROFILE] phase=pathfinding ms=400.0",
                "[PROFILE] phase=legacy_tactical_ai ms=300.0",
                "[PROFILE] phase=purecivformer_neural ms=100.0",
                "[PROFILE] phase=feature_extract ms=100.0",
                "[PROFILE] phase=save_load_sqlite ms=100.0",
            ]
        )
        fb = cpu_prof.parse_turn_csv_profile("", profile_stdout=prof_stdout, wall_ms=1000.0)
        self.assertEqual(fb["backend"], "binary_profile_flag")
        self.assertAlmostEqual(fb["category_pct"][cpu_prof.CAT_PATHFINDING], 40.0, places=1)
        self.assertAlmostEqual(fb["category_pct"][cpu_prof.CAT_NEURAL], 10.0, places=1)

    def test_spawn_overhead_and_cow_headroom_math(self) -> None:
        # 600ms cold spawn+load, 40ms/turn -> 30T sim is 1200ms, total cold is 1800ms -> 33.33% overhead
        # With 2ms CoW fork -> 1202ms -> 1.498x speedup on 30T vs ~1.04x on 360T
        cow = cpu_prof.compute_spawn_overhead_and_cow_headroom(
            cold_spawn_and_load_ms=600.0,
            ms_per_turn=40.0,
            horizons=(10, 30, 60, 360),
            cow_fork_est_ms=2.0,
        )
        h30 = cow["by_horizon"]["30T"]
        h360 = cow["by_horizon"]["360T"]
        self.assertAlmostEqual(h30["overhead_pct"], 33.33, places=1)
        self.assertAlmostEqual(h30["max_cow_fork_speedup_x"], 1800.0 / 1202.0, places=2)
        self.assertGreater(h30["max_cow_fork_speedup_x"], h360["max_cow_fork_speedup_x"])
        self.assertIn("HIGH_VALUE_COW_FORK", cow["recommendation"])

    def test_cli_self_test(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "prof_out"
            rc = cpu_prof.main(["--self-test", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            summ_p = out_dir / "cpu_profile_summary.json"
            rep_p = out_dir / "cpu_profile_report.md"
            self.assertTrue(summ_p.is_file())
            self.assertTrue(rep_p.is_file())
            data = json.loads(summ_p.read_text(encoding="utf-8"))
            self.assertTrue(data["self_test_passed"])
            self.assertEqual(len(data["scenarios"]), 3)


if __name__ == "__main__":
    unittest.main()
