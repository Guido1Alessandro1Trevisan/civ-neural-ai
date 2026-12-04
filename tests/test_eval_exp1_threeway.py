#!/usr/bin/env python3
"""Fast unit tests for Exp1 3-Way Matched Post-Pilot Evaluator (`scripts/eval_exp1_threeway.py`)."""
from __future__ import annotations

import json
import os
import stat
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for p in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_exp1_threeway as e3  # noqa: E402
import eval_gate1_rebaseline as eg1  # noqa: E402
from civ_ai.civ5.eval import stats_ci  # noqa: E402


def _make_arms() -> dict:
    return {
        "M10": e3.ArmSpec(role="M10", name="M10", major="m10.cvnn", spec_dir="spec_m10", w11_econ_fixes=0),
        "A": e3.ArmSpec(role="A", name="ArmA", major="arma.cvnn", spec_dir="spec_a", w11_econ_fixes=0),
        "B": e3.ArmSpec(role="B", name="ArmB", major="armb.cvnn", spec_dir="spec_b", w11_econ_fixes=0),
    }


class TestThreeWayMatrixAndInvariants(unittest.TestCase):
    def test_exact_5_blocks_540_games_seeds_and_eras(self) -> None:
        arms = _make_arms()
        jobs = e3.build_threeway_jobs(blocks=e3.THREEWAY_BLOCKS, arms=arms, seed0=950001)
        self.assertEqual(len(e3.THREEWAY_BLOCKS), 5)
        self.assertEqual(len(jobs), 540)

        expected_blocks = [
            ("Ancient_Solo1v5_Fair_T600", "primary", "ERA_ANCIENT", 600, None, 0),
            ("Ancient_Solo1v5_King100_T600", "secondary", "ERA_ANCIENT", 600, "HANDICAP_KING", 100),
            ("Ancient_Solo1v5_Emp100_T600", "secondary", "ERA_ANCIENT", 600, "HANDICAP_EMPEROR", 100),
            ("Ren_Solo1v5_Fair_T300", "later_era", "ERA_RENAISSANCE", 300, None, 0),
            ("Ren_Solo1v5_King100_T300", "later_era", "ERA_RENAISSANCE", 300, "HANDICAP_KING", 100),
        ]
        self.assertEqual(
            [
                (b.name, b.tier, b.start_era, b.max_turns, b.opp_handicap, b.handicap_pct or 0)
                for b in e3.THREEWAY_BLOCKS
            ],
            expected_blocks,
        )

        # Check every block has 36 matched seeds x 3 arms = 108 games, 3 maps, balanced seats 0..5
        all_seeds = set()
        for blk in e3.THREEWAY_BLOCKS:
            blk_jobs = [j for j in jobs if j["block"] == blk.name]
            self.assertEqual(len(blk_jobs), 108)
            blk_seeds = {j["seed"] for j in blk_jobs}
            self.assertEqual(len(blk_seeds), 36)
            self.assertTrue(all_seeds.isdisjoint(blk_seeds))
            all_seeds |= blk_seeds
            for role in e3.ARM_ROLES:
                arm_jobs = [j for j in blk_jobs if j["arm_role"] == role]
                self.assertEqual(len(arm_jobs), 36)
                self.assertEqual(
                    {j["map_script"] for j in arm_jobs},
                    {"Pangaea.lua", "Continents.lua", "Archipelago.lua"},
                )
                seat_counts = {}
                for j in arm_jobs:
                    seat_counts[j["seat_swap"]] = seat_counts.get(j["seat_swap"], 0) + 1
                self.assertEqual(seat_counts, {f"seat{i}": 6 for i in range(6)})

        # Seeds start at 950001 and stay strictly disjoint from gate1/exp1_eval (<870k) and w10c (>=960k)
        self.assertEqual(min(all_seeds), 950001)
        self.assertTrue(all(950001 <= s < 960000 for s in all_seeds))
        e3.verify_jobs_invariants(jobs, blocks=e3.THREEWAY_BLOCKS, arms=arms)

    def test_env_hygiene_cli_flags_and_defaults(self) -> None:
        ap = e3.build_arg_parser()
        args = ap.parse_args(
            [
                "--m10-major", "/w/m10.cvnn",
                "--m10-spec-dir", "/w/m10_spec",
                "--arma-major", "/w/arma.cvnn",
                "--arma-spec-dir", "/w/arma_spec",
                "--armb-major", "/w/armb.cvnn",
                "--armb-spec-dir", "/w/armb_spec",
            ]
        )
        self.assertIn("civ5-headless-v3-pgo-avx2-clean", args.binary)
        self.assertEqual(args.timeout, 900)
        self.assertEqual(args.seed0, 950001)

        arms = e3._build_arms_from_args(args)
        jobs = e3.build_threeway_jobs(blocks=e3.THREEWAY_BLOCKS, arms=arms, seed0=args.seed0)
        for j in jobs:
            env = j["env"]
            self.assertEqual(env["CIV5_W11_ECON_FIXES"], "0")
            self.assertEqual(env["CIV5_WAR_BRIBE_NN_ENABLE"], "0")
            self.assertEqual(env["CIV5_NN_CITY_FOCUS_ENABLE"], "0")
            if "Fair" in j["block"]:
                self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP", env)
                self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP_PCT", env)
            elif "King100" in j["block"]:
                self.assertEqual(env["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_KING")
                self.assertEqual(env["CIV5_NN_OPPONENT_HANDICAP_PCT"], "100")
            elif "Emp100" in j["block"]:
                self.assertEqual(env["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_EMPEROR")
                self.assertEqual(env["CIV5_NN_OPPONENT_HANDICAP_PCT"], "100")

        # Verify exact --era and --turns CLI flags
        cmd_anc = e3.build_civ5_cmd(
            binary=args.binary,
            db_path="data/equal.db",
            map_script="Pangaea.lua",
            seed=950001,
            max_turns=600,
            start_era="ERA_ANCIENT",
            summary_path="s.csv",
            events_path="e.csv",
        )
        self.assertEqual(cmd_anc[cmd_anc.index("--handicap") + 1], "HANDICAP_PRINCE")
        self.assertEqual(cmd_anc[cmd_anc.index("--era") + 1], "ERA_ANCIENT")
        self.assertEqual(cmd_anc[cmd_anc.index("--turns") + 1], "600")

        cmd_ren = e3.build_civ5_cmd(
            binary=args.binary,
            db_path="data/equal.db",
            map_script="Continents.lua",
            seed=953101,
            max_turns=300,
            start_era="ERA_RENAISSANCE",
            summary_path="s.csv",
            events_path="e.csv",
        )
        self.assertEqual(cmd_ren[cmd_ren.index("--handicap") + 1], "HANDICAP_PRINCE")
        self.assertEqual(cmd_ren[cmd_ren.index("--era") + 1], "ERA_RENAISSANCE")
        self.assertEqual(cmd_ren[cmd_ren.index("--turns") + 1], "300")


class TestLptShardingT600BeforeT300(unittest.TestCase):
    def test_t600_strictly_before_t300_across_shards(self) -> None:
        arms = _make_arms()
        jobs = e3.build_threeway_jobs(blocks=e3.THREEWAY_BLOCKS, arms=arms, seed0=950001)
        for num_shards in (1, 4, 9):
            shards = e3.lpt_shard_jobs(jobs, num_shards=num_shards)
            self.assertEqual(len(shards), num_shards)
            flat_ids = [j["job_id"] for s in shards for j in s]
            self.assertEqual(len(flat_ids), 540)
            self.assertEqual(set(flat_ids), {j["job_id"] for j in jobs})

            costs = []
            for si, s in enumerate(shards):
                seen_t300 = False
                for j in s:
                    if j["max_turns"] == 300:
                        seen_t300 = True
                    elif j["max_turns"] == 600:
                        self.assertFalse(
                            seen_t300, f"Shard {si} (N={num_shards}) scheduled T600 after T300"
                        )
                costs.append(sum(j["est_cost"] for j in s))
            if num_shards > 1:
                self.assertLess((max(costs) - min(costs)) / min(costs), 0.03)


class TestEndToEndThreeWayShardsAndMerge(unittest.TestCase):
    def test_mock_binary_2shards_merge_accounting_and_pairwise_stats(self) -> None:
        """Run a real mock binary on 1 Ancient + 1 Renaissance block across 2 shards and verify merge."""
        mock_bin_code = r"""#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
def get_arg(flag):
    return args[args.index(flag) + 1]

# Strict leak-free CIV5_* sanitization check inside subprocess
assert "CIV5_LEAKED_TEST_VAR" not in os.environ, "Leaked CIV5_* var!"
assert get_arg("--handicap") == "HANDICAP_PRINCE"
assert os.environ["CIV5_W11_ECON_FIXES"] == "0"
assert os.environ["CIV5_WAR_BRIBE_NN_ENABLE"] == "0"
assert os.environ["CIV5_NN_CITY_FOCUS_ENABLE"] == "0"

era = get_arg("--era")
turns = int(get_arg("--turns"))
seed = int(get_arg("--seed"))
sum_p = get_arg("--summary")
ev_p = get_arg("--events")
mask = int(os.environ["CIV5_NN_MASK"], 0)
weights = os.environ["CIV5_NN_WEIGHTS"]

if era == "ERA_ANCIENT":
    assert turns == 600
    assert "CIV5_NN_OPPONENT_HANDICAP" not in os.environ
elif era == "ERA_RENAISSANCE":
    assert turns == 300
    assert os.environ["CIV5_NN_OPPONENT_HANDICAP"] == "HANDICAP_KING"
    assert os.environ["CIV5_NN_OPPONENT_HANDICAP_PCT"] == "100"
else:
    raise AssertionError(f"Unexpected era: {era}")

if "armb" in weights:
    arm = "B"
elif "arma" in weights:
    arm = "A"
else:
    arm = "M10"

nn_pid = [p for p in range(6) if (mask >> p) & 1][0]
opp_pid = [p for p in range(6) if not ((mask >> p) & 1)][0]

mod = seed % 6
# Cover engine_victory (events + stdout), time_victory, external_cutoff cleanly
if mod in (0, 1, 2, 3):
    # Arm B > Arm A > M10 deterministically on matched seeds
    nn_win = True if arm == "B" else (mod in (0, 1, 2) if arm == "A" else mod == 0)
    win_p = nn_pid if nn_win else opp_pid
    sc_p = win_p
    vts_p = win_p
    end_t = (410 + mod * 10) if turns == 600 else (180 + mod * 10)
    if mod in (0, 1):
        with open(ev_p, "w", encoding="utf-8") as f:
            f.write("turn,type,a,a_civ,b,b_civ,detail\n")
            f.write(f"{end_t},victory,{win_p},CIV_X,-1,-,victory_id=1\n")
    else:
        with open(ev_p, "w", encoding="utf-8") as f:
            f.write("turn,type,a,a_civ,b,b_civ,detail\n")
        print(f"game over on turn {end_t}: winning team {win_p}, victory type 2")
elif mod == 4:
    # Time victory (victory_id=0)
    win_p = nn_pid if arm == "B" else opp_pid
    sc_p = win_p
    vts_p = win_p
    end_t = turns
    with open(ev_p, "w", encoding="utf-8") as f:
        f.write("turn,type,a,a_civ,b,b_civ,detail\n")
        f.write(f"{end_t},victory,{win_p},CIV_X,-1,-,victory_id=0\n")
else:
    # External cutoff
    sc_p = nn_pid if arm in ("A", "B") else opp_pid
    vts_p = nn_pid if arm == "B" else opp_pid
    end_t = turns
    with open(ev_p, "w", encoding="utf-8") as f:
        f.write("turn,type,a,a_civ,b,b_civ,detail\n")

with open(sum_p, "w", encoding="utf-8") as f:
    f.write("turn,player,alive,cities,population,production,score,techs,science,military_might,happiness,gold,gold_per_turn,workers,wonders\n")
    for t in (100, end_t):
        for p in range(6):
            sc = 1700 if p == sc_p else 900
            v = 1 if p == vts_p else 0
            f.write(f"{t},{p},1,{4 + 4*v},{40 + 40*v},{70 + 100*v},{sc},{30 + 15*v},{120 + 200*v},{500 + 800*v},8,200,15,3,1\n")
"""
        with tempfile.TemporaryDirectory(prefix="test_exp1_3way_") as td:
            tdir = Path(td)
            mock_bin = tdir / "mock_civ5.py"
            mock_bin.write_text(mock_bin_code, encoding="utf-8")
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

            shards_dir = tdir / "shards"
            shards_dir.mkdir()

            old_leak = os.environ.get("CIV5_LEAKED_TEST_VAR")
            os.environ["CIV5_LEAKED_TEST_VAR"] = "MUST_NOT_LEAK"
            try:
                for si in (0, 1):
                    rc = e3.main(
                        [
                            "--blocks", "Ancient_Solo1v5_Fair_T600,Ren_Solo1v5_King100_T300",
                            "--binary", str(mock_bin),
                            "--db", "dummy.db",
                            "--game-cwd", str(tdir),
                            "--m10-major", "m10.cvnn",
                            "--m10-spec-dir", "",
                            "--arma-major", "arma.cvnn",
                            "--arma-spec-dir", "",
                            "--armb-major", "armb.cvnn",
                            "--armb-spec-dir", "",
                            "--shard-idx", str(si),
                            "--num-shards", "2",
                            "--workers", "4",
                            "--timeout", "30",
                            "--shm-root", str(tdir / f"shm_{si}"),
                            "--out-json", str(shards_dir / f"shard_{si}.json"),
                        ]
                    )
                    self.assertEqual(rc, 0)
            finally:
                if old_leak is None:
                    os.environ.pop("CIV5_LEAKED_TEST_VAR", None)
                else:
                    os.environ["CIV5_LEAKED_TEST_VAR"] = old_leak

            merged_json = tdir / "merged.json"
            merged_md = tdir / "merged.md"
            rc_merge = e3.main(
                [
                    "--merge-dir", str(shards_dir),
                    "--n-boot", "400",
                    "--out-json", str(merged_json),
                    "--out-md", str(merged_md),
                ]
            )
            self.assertEqual(rc_merge, 0)
            rep = json.loads(merged_json.read_text(encoding="utf-8"))

            # Strictly separated blocks, NEVER pooled Ancient + Later-Era
            self.assertIs(rep["cross_era_pooling"], False)
            self.assertNotIn("pooled", rep)
            self.assertEqual(
                list(rep["blocks"].keys()),
                ["Ancient_Solo1v5_Fair_T600", "Ren_Solo1v5_King100_T300"],
            )

            # 100% Accounting across 2 blocks x 108 games = 216 games
            acc = rep["accounting"]
            self.assertTrue(acc["accounting_100pct"])
            self.assertTrue(acc["zero_missing"])
            self.assertEqual(acc["scheduled_total"], 216)
            self.assertEqual(acc["counted_total"], 216)
            self.assertEqual(sum(acc["status_counts"].values()), 216)
            self.assertGreater(acc["status_counts"]["engine_victory"], 0)
            self.assertGreater(acc["status_counts"]["time_victory"], 0)
            self.assertGreater(acc["status_counts"]["external_cutoff"], 0)
            self.assertEqual(acc["status_counts"]["missing"], 0)

            for bname, expected_med in (
                ("Ancient_Solo1v5_Fair_T600", 435.0),
                ("Ren_Solo1v5_King100_T300", 205.0),
            ):
                b = rep["blocks"][bname]
                self.assertTrue(b["accounting"]["exact_match"])
                self.assertEqual(b["accounting"]["n_seeds_matched_all3"], 36)
                for role in ("M10", "A", "B"):
                    arm_acc = b["accounting"]["by_arm"][role]
                    self.assertEqual(arm_acc["scheduled"], 36)
                    self.assertEqual(arm_acc["counted"], 36)
                    self.assertEqual(arm_acc["median_end_turn"], expected_med)
                    self.assertIn("Space Race", b["victory_breakdown"][role])
                    self.assertIn("Domination", b["victory_breakdown"][role])
                    self.assertIn("Time", b["victory_breakdown"][role])
                    self.assertIn("ExternalCutoff", b["victory_breakdown"][role])

                # All 3 pairwise comparisons present on every block for all 4 metrics
                self.assertEqual(
                    set(b["pairwise"].keys()),
                    {"arma_minus_m10", "armb_minus_m10", "armb_minus_arma"},
                )
                for cmp_key in ("arma_minus_m10", "armb_minus_m10", "armb_minus_arma"):
                    cm = b["pairwise"][cmp_key]["metrics"]
                    for m_key in ("true_victory", "vts", "score"):
                        self.assertEqual(cm[m_key]["delta"]["n_seeds"], 36)
                        self.assertEqual(cm[m_key]["delta"]["n_pairs"], 36)
                    # Conditional TrueVic% strictly over engine victories (24/36 seeds here)
                    self.assertEqual(cm["true_victory_conditional"]["delta"]["n_seeds"], 24)
                    self.assertEqual(cm["true_victory_conditional"]["delta"]["n_pairs"], 24)

                # Verify exact McNemar p-value matches stats_ci.exact_mcnemar_pvalue
                d_bm = b["pairwise"]["armb_minus_m10"]["metrics"]["true_victory"]["delta"]
                self.assertGreater(d_bm["delta"], 0.0)
                self.assertEqual(d_bm["n10"], 0)
                self.assertGreater(d_bm["n01"], 0)
                self.assertAlmostEqual(
                    d_bm["mcnemar_p"],
                    stats_ci.exact_mcnemar_pvalue(d_bm["n01"], d_bm["n10"]),
                    places=12,
                )
                self.assertTrue(d_bm["significant_ci"])
                self.assertTrue(d_bm["significant_mcnemar"])

                # Verify Arm B > Arm A > M10 ordering on TrueVic%
                tv_m10 = b["arms"]["M10"]["true_victory"]["mean"]
                tv_a = b["arms"]["A"]["true_victory"]["mean"]
                tv_b = b["arms"]["B"]["true_victory"]["mean"]
                self.assertGreater(tv_b, tv_a)
                self.assertGreater(tv_a, tv_m10)

            md_text = merged_md.read_text(encoding="utf-8")
            self.assertIn("ArmA - M10", md_text)
            self.assertIn("ArmB - M10", md_text)
            self.assertIn("ArmB - ArmA", md_text)
            self.assertIn("Ancient and Later-Era are NEVER pooled", md_text)

            # Drop shard 1 and verify accounting catches missing shard immediately (rc == 2)
            (shards_dir / "shard_1.json").unlink()
            rc_bad = e3.main(["--merge-dir", str(shards_dir), "--n-boot", "100"])
            self.assertEqual(rc_bad, 2)

    def test_missing_record_accounting_and_median_excludes_missing(self) -> None:
        """Missing/crashed games are counted in 100% accounting but excluded from valid starts and median end_turn."""
        arms = _make_arms()
        blk = e3.THREEWAY_BLOCKS[0]
        jobs = e3.build_threeway_jobs(blocks=[blk], arms=arms, seed0=950001)
        recs = []
        for idx, j in enumerate(jobs):
            is_miss = j["arm_role"] == "M10" and idx == 0
            if is_miss:
                recs.append(
                    eg1.parse_terminal_game_record(
                        job=j,
                        summary_path=Path("/nonexistent/summary.csv"),
                        events_path=Path("/nonexistent/events.csv"),
                        stdout_path=Path("/nonexistent/stdout.txt"),
                        rc=124,
                        wall_sec=900.0,
                        error="TIMEOUT after 900s",
                    )
                )
            else:
                recs.append(
                    {
                        "job_id": j["job_id"],
                        "suite": j["suite"],
                        "block": j["block"],
                        "tier": j["tier"],
                        "mode": j["mode"],
                        "start_era": j["start_era"],
                        "arm_role": j["arm_role"],
                        "arm_name": j["arm_name"],
                        "map_label": j["map_label"],
                        "map_script": j["map_script"],
                        "seed": j["seed"],
                        "pair_key": j["pair_key"],
                        "seat_swap": j["seat_swap"],
                        "nn_mask": j["nn_mask"],
                        "mask": j["nn_mask"],
                        "max_turns": j["max_turns"],
                        "outcome_status": "engine_victory",
                        "winner_team": 0,
                        "winner_player": 0,
                        "victory_id": 1,
                        "victory_type": "Space Race",
                        "victory_source": "events.csv",
                        "nn_won_true_vic": True,
                        "nn_won_vts": True,
                        "nn_won_score": True,
                        "vts_valid": True,
                        "vts_winner_pid": 0,
                        "score_winner_pid": 0,
                        "true_victory_winner_pid": 0,
                        "end_turn": 400 + (idx % 5) * 10,
                        "wall_sec": 10.0,
                        "rc": 0,
                        "error": "",
                    }
                )
        payload = {
            "kind": e3.SHARD_KIND,
            "suite": e3.SUITE_NAME,
            "shard_idx": 0,
            "num_shards": 1,
            "expected_total_jobs": len(jobs),
            "scheduled_shard_jobs": len(jobs),
            "counted_shard_jobs": len(recs),
            "scheduled_job_ids": [j["job_id"] for j in jobs],
            "arm_roles": list(e3.ARM_ROLES),
            "arm_names": {r: arms[r].name for r in e3.ARM_ROLES},
            "blocks": [blk.to_dict()],
            "records": recs,
        }
        rep = e3.merge_shard_payloads([payload], n_boot=200, alpha=0.05, rng_seed=42)
        self.assertTrue(rep["accounting"]["accounting_100pct"])
        self.assertFalse(rep["accounting"]["zero_missing"])
        self.assertEqual(rep["accounting"]["status_counts"]["missing"], 1)
        m10_acc = rep["blocks"][blk.name]["accounting"]["by_arm"]["M10"]
        self.assertEqual(m10_acc["scheduled"], 36)
        self.assertEqual(m10_acc["counted"], 36)
        self.assertEqual(m10_acc["valid_starts"], 35)
        self.assertEqual(m10_acc["status_counts"]["missing"], 1)
        m10_valid_turns = [
            r["end_turn"]
            for r in recs
            if r["arm_role"] == "M10" and r["outcome_status"] != "missing"
        ]
        self.assertEqual(m10_acc["median_end_turn"], round(float(statistics.median(m10_valid_turns)), 2))
        self.assertEqual(rep["blocks"][blk.name]["accounting"]["n_seeds_matched_all3"], 35)


class TestDryRunCLI(unittest.TestCase):
    def test_dry_run_full_540_games(self) -> None:
        rc = e3.main(["--dry-run"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
