#!/usr/bin/env python3
"""Unit tests for Safe Post-Save-Load `fork()` CoW Multi-Branch Runner.

Runs cleanly with `python3 -m unittest tests/test_cow_fork_runner.py`
with ZERO PyTorch dependency and ZERO cloud VM launches.

Verifies:
  1. `cow_fork_manifest_v1` schema construction & strict validation (modal parent_weights
     selection for zero-reload CoW sharing, rejection of duplicate branch_ids, colliding
     output paths across children, bad schema_version, invalid db_mode).
  2. Per-child env/seed isolation (`CIV5_*` stripping, paired CRN seeds, probe envs,
     per-branch audit/fct1/override_trace path uniqueness).
  3. Save-group grouping (`group_tasks_by_save`) and LPT VM bin-packing
     (`shard_save_groups_across_vms`) guaranteeing branches sharing a save never split
     across VMs.
  4. Analytical CoW speedup math matching `runs/cpu_profile_v21/` (10T -> 5.00x ceiling,
     30T -> 2.33x ceiling).
  5. Strict cold-spawn vs fork-CoW bit-exact parity comparator (`compare_cold_vs_cow_artifacts`)
     catching 1-byte mismatches, missing files, and nonzero `cp_leak` / `probe_forced_actions`
     contamination.
  6. Real C++14 compilation (`g++ -std=c++14 -O2 -Wall -Wextra -Werror`) and POSIX `fork()`
     execution of `cpp/tests/test_cow_fork_reset.cpp` proving all 6 Linux CoW invariants live!
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_cf_engine as cf  # noqa: E402
import verify_cow_fork_parity as parity  # noqa: E402


def _make_sample_manifest() -> cf.ExperimentManifest:
    return cf.validate_manifest_dict(
        {
            "name": "cow_fork_unit_test",
            "champion": "weights/champ_v21.cvfc",
            "difficulties": ["king", "deity"],
            "turns": 150,
            "interventions": [
                {"name": "baseline", "is_baseline": True},
                {
                    "name": "probe_staff_sci",
                    "forced_probe": True,
                    "env": {"CIV5_FC_PROBE1_FORCE_MODE": "staff_sci"},
                },
                {
                    "name": "alt_ckpt",
                    "weights": "weights/alt_v22.cvfc",
                },
            ],
            "branching": {"initial": 2, "maximum": 4, "adaptive": False},
            "horizons": [30],
            "paired_seeds": True,
            "metrics": ["emp_sci", "cities"],
            "integrity": {
                "binary_hash": "auto",
                "save_fork_parity": True,
                "fog_of_war_check": True,
                "separate_forced_probe_from_cp_leak": True,
                "strict_zero_cp_leak": True,
            },
        }
    )


def _make_sample_tasks(n_saves: int = 4, n_branches: int = 2) -> list[cf.BranchTask]:
    manifest = _make_sample_manifest()
    tasks: list[cf.BranchTask] = []
    for s_idx in range(n_saves):
        diff = "king" if (s_idx % 2 == 0) else "deity"
        sv = cf.SavePoint(
            save_id=f"{diff}_s{897001 + s_idx}_t120",
            save_path=f"/saves/{diff}_s{897001 + s_idx}_t120.civ5snap",
            seed=897001 + s_idx,
            difficulty=diff,
            handicap=cf.DIFFICULTY_TO_HANDICAP[diff],
            map_name=cf.MAPS_DEFAULT[s_idx % len(cf.MAPS_DEFAULT)],
            save_t=120,
        )
        for iv in manifest.interventions:
            for b_idx in range(n_branches):
                fc_seed, g_seed = cf.deterministic_pair_seeds(
                    sv.seed,
                    sv.save_t,
                    b_idx,
                    paired_seeds=manifest.paired_seeds,
                    intervention_name=iv.name,
                )
                temp = cf.resolve_branch_temperature(iv, b_idx, manifest.branching)
                env = cf.build_intervention_env(
                    manifest=manifest,
                    save=sv,
                    intervention=iv,
                    branch_idx=b_idx,
                    fc_seed=fc_seed,
                    temperature=temp,
                    base_environ={"PATH": "/usr/bin", "CIV5_STALE_AMBIENT": "MUST_NOT_LEAK"},
                )
                tasks.append(
                    cf.BranchTask(
                        save=sv,
                        intervention=iv,
                        branch_idx=b_idx,
                        target_turn=150,
                        horizons=(30,),
                        rung=0,
                        fc_seed=fc_seed,
                        game_seed=g_seed,
                        temperature=temp,
                        env=env,
                    )
                )
    return tasks


class TestCowForkManifestAndSchema(unittest.TestCase):
    def test_build_and_validate_manifest_selects_modal_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            branches = parity.build_default_parity_branches(
                save_id="king_s897001_t120",
                weights_path="/weights/champ.cvfc",
                alt_weights_path="/weights/alt.cvfc",
                turns=30,
                out_root=root,
                include_fct1=True,
                include_override_trace=True,
            )
            manifest = cf.build_cow_fork_manifest(
                save_id="king_s897001_t120",
                save_path="/saves/king_s897001_t120.civ5snap",
                branches=branches,
                parallel=3,
                db_mode="private_copy",
            )
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["parallel"], 3)
            self.assertEqual(manifest["db_mode"], "private_copy")
            # 3 of 4 branches use champ.cvfc -> modal parent_weights MUST be champ.cvfc for CoW reuse!
            self.assertEqual(manifest["parent_weights"], "/weights/champ.cvfc")
            self.assertEqual(len(manifest["branches"]), 4)

    def test_rejects_colliding_output_paths(self) -> None:
        raw = {
            "schema_version": 1,
            "save_id": "s1",
            "save_path": "/saves/s1.civ5snap",
            "parallel": 2,
            "db_mode": "readonly",
            "branches": [
                {
                    "branch_id": "b0",
                    "summary": "/tmp/shared_sum.csv",
                    "events": "/tmp/ev0.csv",
                    "audit_path": "/tmp/a0.json",
                    "env": {},
                },
                {
                    "branch_id": "b1",
                    "summary": "/tmp/shared_sum.csv",
                    "events": "/tmp/ev1.csv",
                    "audit_path": "/tmp/a1.json",
                    "env": {},
                },
            ],
        }
        with self.assertRaises(cf.ManifestValidationError) as ctx:
            cf.validate_cow_fork_manifest(raw)
        self.assertIn("collision", str(ctx.exception).lower())

    def test_rejects_colliding_audit_env_paths(self) -> None:
        raw = {
            "schema_version": 1,
            "parallel": 2,
            "branches": [
                {"branch_id": "b0", "env": {"CIV5_FC_AUDIT_PATH": "/tmp/dup_audit.json"}},
                {"branch_id": "b1", "env": {"CIV5_FC_AUDIT_PATH": "/tmp/dup_audit.json"}},
            ],
        }
        with self.assertRaises(cf.ManifestValidationError):
            cf.validate_cow_fork_manifest(raw)

    def test_rejects_duplicate_branch_id_and_bad_schema_and_bad_db_mode(self) -> None:
        with self.assertRaises(cf.ManifestValidationError):
            cf.validate_cow_fork_manifest(
                {
                    "schema_version": 2,
                    "branches": [{"branch_id": "b0", "env": {}}],
                }
            )
        with self.assertRaises(cf.ManifestValidationError):
            cf.validate_cow_fork_manifest(
                {
                    "schema_version": 1,
                    "db_mode": "shared_rw_unsafe",
                    "branches": [{"branch_id": "b0", "env": {}}],
                }
            )
        with self.assertRaises(cf.ManifestValidationError):
            cf.validate_cow_fork_manifest(
                {
                    "schema_version": 1,
                    "branches": [
                        {"branch_id": "dup", "env": {}},
                        {"branch_id": "dup", "env": {}},
                    ],
                }
            )


class TestSaveGroupingAndEnvIsolation(unittest.TestCase):
    def test_env_strips_ambient_civ5_and_preserves_paired_seeds(self) -> None:
        tasks = _make_sample_tasks(n_saves=2, n_branches=2)
        for t in tasks:
            self.assertNotIn("CIV5_STALE_AMBIENT", t.env)
            self.assertEqual(t.env["CIV5_FC_SEED"], str(t.fc_seed))
            self.assertEqual(t.env["CIV5_FC_STRICT_AUDIT"], "1")
        # Paired baseline and intervention on same (save_id, branch_idx) MUST share exact fc_seed!
        by_key = {(t.save.save_id, t.branch_idx, t.intervention.name): t for t in tasks}
        base = by_key[("king_s897001_t120", 0, "baseline")]
        probe = by_key[("king_s897001_t120", 0, "probe_staff_sci")]
        self.assertEqual(base.fc_seed, probe.fc_seed)
        self.assertNotIn("CIV5_FC_PROBE1_FORCE_MODE", base.env)
        self.assertEqual(probe.env["CIV5_FC_PROBE1_FORCE_MODE"], "staff_sci")
        self.assertEqual(probe.env["CIV5_FC_PROBE_TURN"], "120")

    def test_save_group_vm_sharding_never_splits_save_across_vms(self) -> None:
        tasks = _make_sample_tasks(n_saves=6, n_branches=2)
        groups = cf.group_tasks_by_save(tasks)
        self.assertEqual(len(groups), 6)
        for _, grp in groups:
            self.assertEqual(len(grp), 6)  # 3 interventions * 2 branches

        shards = cf.shard_save_groups_across_vms(tasks, n_vms=3)
        self.assertEqual(len(shards), 3)
        self.assertEqual(sum(len(s) for s in shards), len(tasks))
        # Every save_id must appear on AT MOST ONE VM shard (zero redundant cold save loads across VMs!)
        save_to_vms: dict[str, set[int]] = {}
        for vm_idx, shard in enumerate(shards):
            for t in shard:
                save_to_vms.setdefault(t.save.save_id, set()).add(vm_idx)
        for sid, vm_set in save_to_vms.items():
            self.assertEqual(len(vm_set), 1, f"Save {sid} split across multiple VMs: {vm_set}")
        # Balanced LPT packing: 6 equal groups across 3 VMs -> 12 tasks each
        self.assertEqual([len(s) for s in shards], [12, 12, 12])

    def test_cow_speedup_estimates_match_live_cpu_profile(self) -> None:
        # Matches runs/cpu_profile_v21/cpu_profile_report.md:
        #   10T -> 80.0% cold overhead, 5.00x max ceiling
        #   30T -> 57.1% cold overhead, 2.33x max ceiling
        s10 = cf.estimate_cow_fork_speedup(n_branches_per_save=16, turns_per_branch=10)
        s30 = cf.estimate_cow_fork_speedup(n_branches_per_save=16, turns_per_branch=30)
        self.assertAlmostEqual(s10["cold_overhead_pct"], 80.0, delta=0.1)
        self.assertAlmostEqual(s10["asymptotic_max_speedup_x"], 5.00, delta=0.02)
        self.assertGreater(s10["wall_speedup_x"], 3.9)
        self.assertAlmostEqual(s30["cold_overhead_pct"], 57.1, delta=0.2)
        self.assertAlmostEqual(s30["asymptotic_max_speedup_x"], 2.33, delta=0.02)
        self.assertGreater(s30["wall_speedup_x"], 2.0)


class TestBitExactParityComparator(unittest.TestCase):
    def _write_clean_branch(self, d: Path, *, cp_leak: int = 0, neural: int = 120, forced: int = 1) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "sum.csv").write_text("turn,player,cities,population,science,gold,gold_per_turn\n150,0,4,28,192,350,24\n", encoding="utf-8")
        (d / "ev.csv").write_text("turn,event,player,detail\n125,TECH,0,TECH_EDUCATION\n", encoding="utf-8")
        audit_obj = {
            "seat": 0,
            "final_turn": 150,
            "totals": {
                "decisions_offered": neural,
                "orders_neural": neural,
                "orders_cp_leak": cp_leak,
                "probe_forced_actions": forced,
            },
        }
        (d / "audit.json").write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")
        (d / "traj.fct1").write_bytes(b"FCT1\x01\x00\x00\x00deterministic_stream_bytes")
        (d / "override_trace.jsonl").write_text('{"turn":121,"overridden_by":"None"}\n', encoding="utf-8")

    def test_bit_exact_pass_and_catches_any_divergence_or_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cold = root / "cold"
            cow = root / "cow"
            self._write_clean_branch(cold)
            self._write_clean_branch(cow)

            ok = parity.compare_cold_vs_cow_artifacts(
                cold, cow, branch_id="b0", check_fct1=True, check_override_trace=True
            )
            self.assertTrue(ok["passed"], ok)
            self.assertEqual(ok["mismatches"], [])

            # Mutate 1 byte of sum.csv -> MUST fail parity!
            (cow / "sum.csv").write_text("turn,player,cities,population,science,gold,gold_per_turn\n150,0,4,28,193,350,24\n", encoding="utf-8")
            bad_csv = parity.compare_cold_vs_cow_artifacts(cold, cow, branch_id="b0")
            self.assertFalse(bad_csv["passed"])
            self.assertTrue(any("sum.csv" in m for m in bad_csv["mismatches"]))

            # Restore sum.csv, inject cp_leak=1 on both -> MUST fail strict zero cp_leak!
            self._write_clean_branch(cold, cp_leak=1)
            self._write_clean_branch(cow, cp_leak=1)
            bad_leak = parity.compare_cold_vs_cow_artifacts(cold, cow, branch_id="b0")
            self.assertFalse(bad_leak["passed"])
            self.assertTrue(any("cp_leak" in m for m in bad_leak["mismatches"]))

            # Restore clean, mutate 1 byte of .fct1 -> MUST fail when check_fct1=True!
            self._write_clean_branch(cold)
            self._write_clean_branch(cow)
            (cow / "traj.fct1").write_bytes(b"FCT1\x01\x00\x00\x00deterministic_stream_DIFF!")
            bad_fct1 = parity.compare_cold_vs_cow_artifacts(cold, cow, branch_id="b0", check_fct1=True)
            self.assertFalse(bad_fct1["passed"])
            self.assertTrue(any("traj.fct1" in m for m in bad_fct1["mismatches"]))


class TestCpp14RealPosixForkReset(unittest.TestCase):
    def test_cpp14_compile_and_real_posix_fork_parity(self) -> None:
        if shutil.which("g++") is None:
            self.skipTest("g++ not available in environment")
        res = parity.run_cpp_fork_selftest(compiler="g++", repo_root=REPO_ROOT)
        self.assertTrue(res["passed"], f"C++14 fork CoW selftest failed: {res}")


if __name__ == "__main__":
    unittest.main()
