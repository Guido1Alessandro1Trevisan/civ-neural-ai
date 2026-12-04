#!/usr/bin/env python3
"""Fast unit tests for Gate 1 Frozen Re-Baseline & VP-Fix A/B Evaluator (`scripts/eval_gate1_rebaseline.py`)."""
from __future__ import annotations

import json
import os
import stat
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

import eval_gate1_rebaseline as eg1  # noqa: E402
from civ_ai.civ5.eval import stats_ci  # noqa: E402
from civ_ai.civ5.training.dataset import parse_game_outcomes_v2  # noqa: E402


def _write_summary_csv(
    path: Path,
    *,
    end_turn: int = 420,
    score_leader: int = 0,
    vts_leader: int = 1,
) -> None:
    """Write a valid 6-player summary.csv where `score_leader` and `vts_leader` can differ."""
    header = (
        "turn,player,alive,cities,population,production,score,techs,science,"
        "military_might,happiness,gold,gold_per_turn,workers,wonders\n"
    )
    rows = []
    for turn in (100, end_turn):
        for p in range(6):
            is_sc = p == score_leader
            is_vts = p == vts_leader
            score = 1800 if is_sc else (1200 if is_vts else 900)
            wonders = 8 if is_sc else 1
            cities = 9 if is_vts else (3 if is_sc else 4)
            pop = 95 if is_vts else 40
            prod = 220 if is_vts else 70
            techs = 55 if is_vts else 35
            sci = 450 if is_vts else 140
            mil = 1800 if is_vts else 500
            hap = 10 if is_vts else 4
            rows.append(
                f"{turn},{p},1,{cities},{pop},{prod},{score},{techs},{sci},"
                f"{mil},{hap},300,25,4,{wonders}\n"
            )
    path.write_text(header + "".join(rows), encoding="utf-8")


def _sample_job(
    *,
    nn_mask: str = "0x01",
    max_turns: int = 420,
    arm_role: str = "A",
    arm_name: str = "M10",
    block: str = "Solo1v5_T420_Fair",
    seed: int = 810001,
    seat_swap: str = "seat0",
) -> dict:
    return {
        "job_id": f"gate1a__{block}__s{seed}_pangaea__{seat_swap}__{arm_role}_{arm_name}",
        "suite": "gate1a",
        "block": block,
        "tier": "primary",
        "mode": "solo1v5" if seat_swap.startswith("seat") else "mirror",
        "arm_role": arm_role,
        "arm_name": arm_name,
        "map_label": "Pangaea",
        "map_script": "Pangaea.lua",
        "seed": seed,
        "pair_key": f"s{seed}_pangaea",
        "seat_swap": seat_swap,
        "nn_mask": nn_mask,
        "max_turns": max_turns,
    }


class TestSuiteDefinitionsAndSeeds(unittest.TestCase):
    def test_gate1a_exact_counts_and_blocks(self) -> None:
        arm_a = eg1.ArmSpec(role="A", name="M10", major="m10.cvnn", spec_dir="spec_m10", w11_econ_fixes=0)
        arm_b = eg1.ArmSpec(role="B", name="M11", major="m11.cvnn", spec_dir="spec_m11", w11_econ_fixes=0)
        jobs = eg1.build_suite_jobs(suite="gate1a", blocks=eg1.GATE1A_BLOCKS, arm_a=arm_a, arm_b=arm_b)

        primary = [j for j in jobs if j["tier"] == "primary"]
        secondary = [j for j in jobs if j["tier"] == "secondary"]
        self.assertEqual(len(primary), 216)
        self.assertEqual(len(secondary), 432)
        self.assertEqual(len(jobs), 648)

        # Verify Solo 1v5 Fair/King/Emp each have 36g/arm across 12 seeds x 3 maps rotating seats 0..5
        solo_fair_a = [j for j in jobs if j["block"] == "Solo1v5_T420_Fair" and j["arm_role"] == "A"]
        self.assertEqual(len(solo_fair_a), 36)
        self.assertEqual({j["map_script"] for j in solo_fair_a}, {"Pangaea.lua", "Continents.lua", "Archipelago.lua"})
        seat_counts = {}
        for j in solo_fair_a:
            seat_counts[j["seat_swap"]] = seat_counts.get(j["seat_swap"], 0) + 1
        self.assertEqual(seat_counts, {f"seat{i}": 6 for i in range(6)})
        eg1.verify_jobs_invariants(jobs, suite="gate1a", blocks=eg1.GATE1A_BLOCKS, arm_a=arm_a, arm_b=arm_b)

    def test_gate1b_exact_counts_and_econ_fix_ab(self) -> None:
        arm_a = eg1.ArmSpec(role="A", name="M11_fix0", major="m11.cvnn", spec_dir="spec_m11", w11_econ_fixes=0)
        arm_b = eg1.ArmSpec(role="B", name="M11_fix1", major="m11.cvnn", spec_dir="spec_m11", w11_econ_fixes=1)
        jobs = eg1.build_suite_jobs(suite="gate1b", blocks=eg1.GATE1B_BLOCKS, arm_a=arm_a, arm_b=arm_b)

        self.assertEqual(len(jobs), 432)
        self.assertEqual(sum(1 for j in jobs if j["tier"] == "primary"), 216)
        self.assertEqual(sum(1 for j in jobs if j["tier"] == "secondary"), 216)
        for j in jobs:
            expected_fix = "0" if j["arm_role"] == "A" else "1"
            self.assertEqual(j["env"]["CIV5_W11_ECON_FIXES"], expected_fix)
            self.assertEqual(j["env"]["CIV5_NN_WEIGHTS"], "m11.cvnn")
            self.assertEqual(j["env"]["CIV5_WAR_BRIBE_NN_ENABLE"], "0")
            self.assertEqual(j["env"]["CIV5_NN_CITY_FOCUS_ENABLE"], "0")
        eg1.verify_jobs_invariants(jobs, suite="gate1b", blocks=eg1.GATE1B_BLOCKS, arm_a=arm_a, arm_b=arm_b)

    def test_exp1_eval_disjoint_offset_50000_seeds(self) -> None:
        a = eg1.ArmSpec(role="A", name="Base", major="a.cvnn", w11_econ_fixes=0)
        b = eg1.ArmSpec(role="B", name="Exp1", major="b.cvnn", w11_econ_fixes=0)
        jobs_1a = eg1.build_suite_jobs(suite="gate1a", blocks=eg1.GATE1A_BLOCKS, arm_a=a, arm_b=b)
        jobs_1b = eg1.build_suite_jobs(suite="gate1b", blocks=eg1.GATE1B_BLOCKS, arm_a=a, arm_b=b)
        jobs_e1 = eg1.build_suite_jobs(suite="exp1_eval", blocks=eg1.EXP1_EVAL_BLOCKS, arm_a=a, arm_b=b)

        self.assertEqual(len(jobs_e1), 648)
        self.assertEqual(
            eg1.suite_base_seed("exp1_eval") - eg1.suite_base_seed("gate1a"),
            50000,
        )
        seeds_1a = {j["seed"] for j in jobs_1a}
        seeds_1b = {j["seed"] for j in jobs_1b}
        seeds_e1 = {j["seed"] for j in jobs_e1}
        self.assertTrue(seeds_1a.isdisjoint(seeds_1b))
        self.assertTrue(seeds_1a.isdisjoint(seeds_e1))
        self.assertTrue(seeds_1b.isdisjoint(seeds_e1))
        # Also disjoint from eval_w10c_certified.py's 960001 range
        self.assertTrue(all(s < 950000 for s in seeds_1a | seeds_1b | seeds_e1))


class TestLeakFreeEnvAndSpecialists(unittest.TestCase):
    def test_fair_unsets_opp_handicap_and_king_sets_100(self) -> None:
        arm = eg1.ArmSpec(
            role="A",
            name="M11",
            major="/w/major.cvnn",
            tact_weights="/w/tact.cvnn",
            diplo_weights="/w/diplo.cvnn",
            civics_weights="/w/civics.cvnn",
            econ_weights="/w/econ.cvnn",
            cs_weights="/w/cs.cvnn",
            barb_weights="/w/barb.cvnn",
            w11_econ_fixes=1,
        )
        env_fair = eg1.build_clean_game_env(arm=arm, mask="0x01", opp_handicap=None, handicap_pct=None)
        self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP", env_fair)
        self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP_PCT", env_fair)
        self.assertEqual(env_fair["CIV5_W11_ECON_FIXES"], "1")
        self.assertEqual(env_fair["CIV5_WAR_BRIBE_NN_ENABLE"], "0")
        self.assertEqual(env_fair["CIV5_NN_CITY_FOCUS_ENABLE"], "0")
        self.assertEqual(env_fair["CIV5_TACTICAL_NN_WEIGHTS"], "/w/tact.cvnn")
        self.assertEqual(env_fair["CIV5_DIPLO_NN_WEIGHTS"], "/w/diplo.cvnn")
        self.assertEqual(env_fair["CIV5_CIVICS_NN_WEIGHTS"], "/w/civics.cvnn")
        self.assertEqual(env_fair["CIV5_CIVICS_WEIGHTS"], "/w/civics.cvnn")
        self.assertEqual(env_fair["CIV5_ECON_NN_WEIGHTS"], "/w/econ.cvnn")
        self.assertEqual(env_fair["CIV5_ECON_NN_MODE"], "greedy")
        self.assertEqual(env_fair["CIV5_ECON_NN_MASK"], "0x01")
        self.assertEqual(env_fair["CIV5_CS_NN_WEIGHTS"], "/w/cs.cvnn")
        self.assertEqual(env_fair["CIV5_BARB_NN_WEIGHTS"], "/w/barb.cvnn")

        env_king = eg1.build_clean_game_env(arm=arm, mask="0x55555555", opp_handicap="HANDICAP_KING", handicap_pct=100)
        self.assertEqual(env_king["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_KING")
        self.assertEqual(env_king["CIV5_NN_OPPONENT_HANDICAP_PCT"], "100")

        cmd = eg1.build_civ5_cmd(
            binary="/bin/civ5",
            db_path="data/equal.db",
            map_script="Pangaea.lua",
            seed=810001,
            max_turns=420,
            summary_path="s.csv",
            events_path="e.csv",
        )
        self.assertEqual(cmd[cmd.index("--handicap") + 1], "HANDICAP_PRINCE")


class TestOutcomeAccountingAndPrecedence(unittest.TestCase):
    def test_all_four_outcome_statuses_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_g1_out_") as td:
            tdir = Path(td)
            job = _sample_job(nn_mask="0x01", max_turns=420)  # seat 0 is NN

            # 1. engine_victory via 7-column C++ events.csv (victory_id=1, NN seat 0 wins)
            s1 = tdir / "s1.csv"
            e1 = tdir / "e1.csv"
            o1 = tdir / "o1.txt"
            _write_summary_csv(s1, end_turn=340, score_leader=2, vts_leader=3)
            e1.write_text(
                "turn,type,a,a_civ,b,b_civ,detail\n"
                "120,capture,0,CIV_A,2,CIV_B,city\n"
                "130,capture,24,CS_X,26,CS_Y,cs_noise\n"
                "340,victory,0,CIV_A,-1,-,victory_id=1\n",
                encoding="utf-8",
            )
            # Even if stdout.txt disagrees, events.csv MUST win and never double-count!
            o1.write_text("game over on turn 340: winning team 4, victory type 2\n", encoding="utf-8")
            rec1 = eg1.parse_terminal_game_record(
                job=job, summary_path=s1, events_path=e1, stdout_path=o1, rc=0, wall_sec=12.3
            )
            self.assertEqual(rec1["outcome_status"], "engine_victory")
            self.assertEqual(rec1["victory_source"], "events.csv")
            self.assertEqual(rec1["winner_team"], 0)
            self.assertEqual(rec1["winner_player"], 0)
            self.assertEqual(rec1["victory_id"], 1)
            self.assertTrue(rec1["nn_won_true_vic"])
            self.assertTrue(rec1["nn_won_vts"])  # engine victory takes precedence for VTS
            self.assertFalse(rec1["nn_won_score"])  # pure score leader was seat 2
            self.assertEqual(rec1["end_turn"], 340)
            self.assertEqual(rec1["nn_caps"], 1)  # CS ID 24 ignored despite bit 24!
            self.assertEqual(rec1["nn_lost"], 0)

            # Verify parity with dataset.parse_game_outcomes_v2
            ds_out = parse_game_outcomes_v2(s1, events_csv=e1, stdout_txt=o1)
            self.assertTrue(ds_out.true_victory)
            self.assertEqual(ds_out.winner_player, 0)

            # 2. engine_victory via stdout.txt fallback (clean binary without events victory row)
            e2 = tdir / "e2.csv"
            o2 = tdir / "o2.txt"
            e2.write_text("turn,type,a,a_civ,b,b_civ,detail\n", encoding="utf-8")
            o2.write_text("loading...\ngame over on turn 355: winning team 3, victory type 2\n", encoding="utf-8")
            rec2 = eg1.parse_terminal_game_record(
                job=job, summary_path=s1, events_path=e2, stdout_path=o2, rc=0, wall_sec=11.1
            )
            self.assertEqual(rec2["outcome_status"], "engine_victory")
            self.assertEqual(rec2["victory_source"], "stdout.txt")
            self.assertEqual(rec2["winner_team"], 3)
            self.assertEqual(rec2["winner_player"], 3)
            self.assertEqual(rec2["victory_id"], 2)
            self.assertFalse(rec2["nn_won_true_vic"])  # opponent seat 3 won

            # 3. time_victory (victory_id == 0 in events.csv overrides stdout.txt!)
            e3 = tdir / "e3.csv"
            o3 = tdir / "o3.txt"
            e3.write_text("turn,type,a,b,detail\n420,victory,0,-1,victory_id=0\n", encoding="utf-8")
            o3.write_text("game over on turn 420: winning team 0, victory type 2\n", encoding="utf-8")
            rec3 = eg1.parse_terminal_game_record(
                job=job, summary_path=s1, events_path=e3, stdout_path=o3, rc=0, wall_sec=14.0
            )
            self.assertEqual(rec3["outcome_status"], "time_victory")
            self.assertEqual(rec3["victory_source"], "events.csv")
            self.assertEqual(rec3["victory_id"], 0)
            self.assertEqual(rec3["winner_team"], 0)
            self.assertFalse(rec3["nn_won_true_vic"])  # Time victory is NEVER true_vic!

            # 4. external_cutoff (valid summary.csv at max_turns, no engine/time victory)
            s4 = tdir / "s4.csv"
            e4 = tdir / "e4.csv"
            o4 = tdir / "o4.txt"
            _write_summary_csv(s4, end_turn=420, score_leader=0, vts_leader=1)
            e4.write_text("turn,type,a,b,detail\n", encoding="utf-8")
            o4.write_text("game over on turn 420: winning team 0, victory type -1\n", encoding="utf-8")
            rec4 = eg1.parse_terminal_game_record(
                job=job, summary_path=s4, events_path=e4, stdout_path=o4, rc=0, wall_sec=15.0
            )
            self.assertEqual(rec4["outcome_status"], "external_cutoff")
            self.assertEqual(rec4["winner_team"], -1)
            self.assertEqual(rec4["winner_player"], -1)
            self.assertFalse(rec4["nn_won_true_vic"])
            self.assertTrue(rec4["nn_won_score"])  # seat 0 won score
            self.assertFalse(rec4["nn_won_vts"])  # seat 1 won VTS!
            self.assertEqual(rec4["end_turn"], 420)

            # Verify VTS parity with dataset.parse_game_outcomes_v2 on external_cutoff
            ds_cut = parse_game_outcomes_v2(s4, events_csv=e4, stdout_txt=o4)
            self.assertFalse(ds_cut.true_victory)
            self.assertEqual(ds_cut.vts_leader, 1)

            # 5. missing (crash rc!=0 OR missing summary.csv)
            rec5_rc = eg1.parse_terminal_game_record(
                job=job, summary_path=s4, events_path=e4, stdout_path=o4, rc=124, wall_sec=600.0, error="TIMEOUT"
            )
            self.assertEqual(rec5_rc["outcome_status"], "missing")
            self.assertFalse(rec5_rc["nn_won_true_vic"])
            self.assertIsNone(rec5_rc["nn_won_vts"])
            self.assertIsNone(rec5_rc["nn_won_score"])
            self.assertEqual(rec5_rc["end_turn"], 0)

            rec5_nosum = eg1.parse_terminal_game_record(
                job=job, summary_path=tdir / "does_not_exist.csv", events_path=e4, stdout_path=o4, rc=0, wall_sec=2.0
            )
            self.assertEqual(rec5_nosum["outcome_status"], "missing")

            # Required schema fields check across all records
            req_fields = {
                "outcome_status",
                "winner_team",
                "winner_player",
                "nn_mask",
                "nn_won_true_vic",
                "nn_won_vts",
                "nn_won_score",
                "end_turn",
                "map_script",
                "seed",
                "seat_swap",
                "arm_name",
                "wall_sec",
            }
            for rec in (rec1, rec2, rec3, rec4, rec5_rc, rec5_nosum):
                self.assertTrue(req_fields.issubset(rec.keys()))


class TestLptShardingAndEndToEndMerge(unittest.TestCase):
    def test_lpt_sharding_t420_first_and_exact_partition(self) -> None:
        a = eg1.ArmSpec(role="A", name="M10", major="m10.cvnn", w11_econ_fixes=0)
        b = eg1.ArmSpec(role="B", name="M11", major="m11.cvnn", w11_econ_fixes=0)
        jobs = eg1.build_suite_jobs(suite="gate1a", blocks=eg1.GATE1A_BLOCKS, arm_a=a, arm_b=b)
        shards = eg1.lpt_shard_jobs(jobs, num_shards=9)

        self.assertEqual(len(shards), 9)
        flat_ids = [j["job_id"] for s in shards for j in s]
        self.assertEqual(len(flat_ids), len(jobs))
        self.assertEqual(set(flat_ids), {j["job_id"] for j in jobs})

        costs = []
        for s in shards:
            seen_t200 = False
            for j in s:
                if j["max_turns"] == 200:
                    seen_t200 = True
                elif j["max_turns"] == 420:
                    self.assertFalse(seen_t200, "T420 job must never appear after T200 in any shard")
            costs.append(sum(j["est_cost"] for j in s))
        self.assertLess((max(costs) - min(costs)) / min(costs), 0.02)

    def test_end_to_end_mock_binary_shards_and_merge(self) -> None:
        """Run a real mock binary across 2 shards, verify clean CIV5_* env + 100% merge + exact McNemar."""
        mock_bin_code = r"""#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
def get_arg(flag):
    return args[args.index(flag) + 1]

# Strict leak-free env assertions inside the subprocess!
assert "CIV5_LEAKED_PARENT_VAR" not in os.environ, "Leaked CIV5_* parent var!"
assert get_arg("--handicap") == "HANDICAP_PRINCE"
assert os.environ["CIV5_WAR_BRIBE_NN_ENABLE"] == "0"
assert os.environ["CIV5_NN_CITY_FOCUS_ENABLE"] == "0"
fix = os.environ["CIV5_W11_ECON_FIXES"]
assert fix in ("0", "1")
mask = int(os.environ["CIV5_NN_MASK"], 0)
seed = int(get_arg("--seed"))
turns = int(get_arg("--turns"))
sum_p = get_arg("--summary")
ev_p = get_arg("--events")

nn_pids = [p for p in range(6) if (mask >> p) & 1]
opp_pids = [p for p in range(6) if not ((mask >> p) & 1)]

# Deterministic outcomes covering engine_victory (events + stdout), time_victory, external_cutoff
mod = seed % 6
if turns == 420 and mod in (0, 1, 2, 3):
    # Arm B (fix=1) wins more engine victories than Arm A (fix=0)
    nn_win = True if fix == "1" else (mod in (0, 1))
    win_p = nn_pids[0] if nn_win else opp_pids[0]
    sc_p = win_p
    vts_p = win_p
    end_t = 350
    if mod in (0, 1):
        # events.csv victory
        with open(ev_p, "w", encoding="utf-8") as f:
            f.write("turn,type,a,a_civ,b,b_civ,detail\n")
            f.write(f"{end_t},victory,{win_p},CIV_X,-1,-,victory_id=1\n")
    else:
        # stdout.txt fallback only
        with open(ev_p, "w", encoding="utf-8") as f:
            f.write("turn,type,a,a_civ,b,b_civ,detail\n")
        print(f"game over on turn {end_t}: winning team {win_p}, victory type 2")
elif turns == 420 and mod == 4:
    # official Time victory (victory_id=0)
    win_p = nn_pids[0] if fix == "1" else opp_pids[0]
    sc_p = win_p
    vts_p = win_p
    end_t = 420
    with open(ev_p, "w", encoding="utf-8") as f:
        f.write("turn,type,a,a_civ,b,b_civ,detail\n")
        f.write(f"{end_t},victory,{win_p},CIV_X,-1,-,victory_id=0\n")
else:
    # external_cutoff
    sc_p = nn_pids[0] if (fix == "1" or mod == 5) else opp_pids[0]
    vts_p = nn_pids[0] if fix == "1" else opp_pids[0]
    end_t = turns
    with open(ev_p, "w", encoding="utf-8") as f:
        f.write("turn,type,a,a_civ,b,b_civ,detail\n")

with open(sum_p, "w", encoding="utf-8") as f:
    f.write("turn,player,alive,cities,population,production,score,techs,science,military_might,happiness,gold,gold_per_turn,workers,wonders\n")
    for t in (100, end_t):
        for p in range(6):
            sc = 1500 if p == sc_p else 900
            v = 1 if p == vts_p else 0
            f.write(f"{t},{p},1,{4 + 4*v},{40 + 40*v},{70 + 100*v},{sc},{30 + 15*v},{120 + 200*v},{500 + 800*v},8,200,15,3,1\n")
"""
        with tempfile.TemporaryDirectory(prefix="test_g1_e2e_") as td:
            tdir = Path(td)
            mock_bin = tdir / "mock_civ5.py"
            mock_bin.write_text(mock_bin_code, encoding="utf-8")
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

            shards_dir = tdir / "shards"
            shards_dir.mkdir()

            # Inject a leaked CIV5_* var into parent env to verify strict stripping
            old_leak = os.environ.get("CIV5_LEAKED_PARENT_VAR")
            os.environ["CIV5_LEAKED_PARENT_VAR"] = "SHOULD_BE_STRIPPED"
            try:
                for si in (0, 1):
                    rc = eg1.main(
                        [
                            "--suite", "gate1b",
                            "--blocks", "Solo1v5_T420_Fair,Mirror3v3_T200_King100",
                            "--binary", str(mock_bin),
                            "--db", "dummy.db",
                            "--game-cwd", str(tdir),
                            "--major", "m11.cvnn",
                            "--spec-dir", "spec_m11",
                            "--shard-idx", str(si),
                            "--num-shards", "2",
                            "--workers", "4",
                            "--shm-root", str(tdir / f"shm_{si}"),
                            "--out-json", str(shards_dir / f"shard_{si}.json"),
                        ]
                    )
                    self.assertEqual(rc, 0)
            finally:
                if old_leak is None:
                    os.environ.pop("CIV5_LEAKED_PARENT_VAR", None)
                else:
                    os.environ["CIV5_LEAKED_PARENT_VAR"] = old_leak

            merged_json = tdir / "merged.json"
            merged_md = tdir / "merged.md"
            rc_merge = eg1.main(
                [
                    "--merge-dir", str(shards_dir),
                    "--n-boot", "400",
                    "--out-json", str(merged_json),
                    "--out-md", str(merged_md),
                ]
            )
            self.assertEqual(rc_merge, 0)
            rep = json.loads(merged_json.read_text(encoding="utf-8"))
            acc = rep["accounting"]
            self.assertTrue(acc["accounting_100pct"])
            self.assertTrue(acc["zero_missing"])
            self.assertEqual(acc["scheduled_total"], 144)  # 72 + 72
            self.assertEqual(acc["counted_total"], 144)
            self.assertEqual(sum(acc["status_counts"].values()), 144)
            self.assertGreater(acc["status_counts"]["engine_victory"], 0)
            self.assertGreater(acc["status_counts"]["time_victory"], 0)
            self.assertGreater(acc["status_counts"]["external_cutoff"], 0)
            self.assertEqual(acc["status_counts"]["missing"], 0)

            # Verify exact McNemar p-value matches stats_ci.exact_mcnemar_pvalue
            tv_delta = rep["blocks"]["Solo1v5_T420_Fair"]["metrics"]["true_victory"]["delta_b_minus_a"]
            self.assertEqual(tv_delta["n_pairs"], 36)
            self.assertGreater(tv_delta["n01"], 0)
            self.assertEqual(tv_delta["n10"], 0)
            self.assertAlmostEqual(
                tv_delta["mcnemar_p"],
                stats_ci.exact_mcnemar_pvalue(tv_delta["n01"], tv_delta["n10"]),
                places=12,
            )
            self.assertTrue(tv_delta["significant_mcnemar"])
            self.assertIn("100% Accounting Verification", merged_md.read_text(encoding="utf-8"))

            # Drop shard 1 and verify accounting catches the missing shard immediately (rc == 2)
            (shards_dir / "shard_1.json").unlink()
            rc_bad = eg1.main(["--merge-dir", str(shards_dir), "--n-boot", "100"])
            self.assertEqual(rc_bad, 2)


class TestDryRunCLI(unittest.TestCase):
    def test_dry_run_all_three_suites(self) -> None:
        for argv in (
            ["--suite", "gate1a", "--dry-run"],
            ["--suite", "gate1b", "--dry-run"],
            ["--suite", "exp1_eval", "--arm-a-name", "M11", "--arm-b-name", "Exp1", "--dry-run"],
        ):
            self.assertEqual(eg1.main(argv), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
