#!/usr/bin/env python3
"""Unit tests for `scripts/debug_gameplay_forensics.py`.

Verifies every strategic failure metric on deterministic synthetic CSV games
(Continents M13-like pop-stall + wonder-hoard + tech-lead-choke + idle-army +
deadlocked-war; early-suicide-war + early-rush cap-fall; clean NN Space win;
combined JSONL+CSV enrichment; negative/boundary cases) AND validates real
840-game Wave 2 JSONL end-to-end execution (<2s).
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

CIV_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = CIV_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import debug_gameplay_forensics as dgf  # noqa: E402


def _write_continents_choke_game(gdir: Path) -> None:
    """Reproduce the exact M13 Continents failure profile in a full CSV game:
      - Seat 0 (NN) leads Tech at T170 (64 vs 60) yet loses Space Race to P2 at T250 -> TechLeadChoke!
      - Pop freezes at 70 from T110..T205 while happiness == +102 -> high PopStallTurns% & WastedHappinessMean!
      - Builds 21 World Wonders (15 after T110) while losing Space Race -> LateWondersBuilt=15 & WonderHoard!
      - Fields 96 military units from T150..T250 with 0 captures all game -> IdleArmyRate%!
      - War vs P1 from T120..T185 (65t) with 0 captures by either side -> DeadlockedWarRate%!
      - ProdGapToWinner at T150 / T200 / EndTurn exact (0.50x / 0.40x / 0.30x).
    """
    gdir.mkdir(parents=True, exist_ok=True)
    summary_cols = [
        "turn", "player", "civ", "alive", "cities", "population", "production",
        "science", "techs", "workers", "improved_plots", "happiness", "wonders",
        "military_units", "military_might", "score",
    ]
    with (gdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_cols)
        w.writeheader()
        for t in range(1, 251):
            if t < 110:
                nn_pop = 4 + int((t / 110.0) * 66)
                nn_hap = 8.0
            elif t <= 205:
                nn_pop = 70
                nn_hap = 102.0
            else:
                nn_pop = 70 + (t - 205)
                nn_hap = 60.0

            nn_wonders = 6 if t <= 110 else min(21, 6 + int(((t - 110) / 140.0) * 15 + 0.99))
            if t == 250:
                nn_wonders = 21

            nn_mil_u = 96 if t >= 150 else 15
            nn_techs = 64 if t == 170 else (55 if t == 150 else int(t * 0.32))
            p2_techs = 60 if t == 170 else (56 if t == 150 else int(t * 0.31))
            p1_techs = 50 if t == 170 else int(t * 0.28)

            if t == 150:
                nn_prod, p2_prod = 100.0, 200.0
            elif t == 200:
                nn_prod, p2_prod = 120.0, 300.0
            elif t == 250:
                nn_prod, p2_prod = 120.0, 400.0
            else:
                nn_prod, p2_prod = 80.0, 150.0

            rows = [
                {
                    "turn": t, "player": 0, "civ": "TXT_KEY_CIV_KOREA_SHORT_DESC", "alive": 1,
                    "cities": 4, "population": nn_pop, "production": nn_prod,
                    "science": 400.0, "techs": nn_techs, "workers": 2,
                    "improved_plots": 28, "happiness": nn_hap, "wonders": nn_wonders,
                    "military_units": nn_mil_u, "military_might": 5000.0, "score": 1500.0,
                },
                {
                    "turn": t, "player": 1, "civ": "TXT_KEY_CIV_ROME_SHORT_DESC", "alive": 1,
                    "cities": 6, "population": 90, "production": 180.0,
                    "science": 300.0, "techs": p1_techs, "workers": 6,
                    "improved_plots": 70, "happiness": 15.0, "wonders": 2,
                    "military_units": 30, "military_might": 3000.0, "score": 1200.0,
                },
                {
                    "turn": t, "player": 2, "civ": "TXT_KEY_CIV_BABYLON_SHORT_DESC", "alive": 1,
                    "cities": 8, "population": 130, "production": p2_prod,
                    "science": 500.0, "techs": p2_techs, "workers": 8,
                    "improved_plots": 110, "happiness": 20.0, "wonders": 4,
                    "military_units": 35, "military_might": 4000.0, "score": 1400.0,
                },
            ]
            for r in rows:
                w.writerow(r)

    with (gdir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        ew = csv.writer(f)
        ew.writerow(["turn", "type", "a", "a_civ", "b", "b_civ", "detail"])
        ew.writerow([1, "found", 0, "Korea", -1, "-", "TXT_KEY_CITY_NAME_SEOUL"])
        ew.writerow([120, "war", 0, "Korea", 1, "Rome", "declared"])
        ew.writerow([185, "peace", 0, "Korea", 1, "Rome", "warvaluelost_a=100 warvaluelost_b=100"])
        ew.writerow([250, "victory", 2, "Babylon", -1, "-", "victory_id=1"])


def _write_early_suicide_and_rush_game(parent: Path, prefix: str = "rush01") -> None:
    """Flat prefix-named CSV bundle (`rush01_summary.csv`, `rush01_events.csv`, `rush01_cities.csv`)."""
    parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "turn", "player", "civ", "alive", "cities", "population", "production",
        "science", "techs", "workers", "improved_plots", "happiness", "wonders",
        "military_units", "military_might", "score",
    ]
    with (parent / f"{prefix}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in range(1, 131):
            nn_alive = 1 if t < 96 else 0
            nn_cities = 1 if t < 95 else 0
            p0_mil = 200.0
            p1_mil = 400.0
            nn_mil = 120.0 if t <= 70 else (150.0 if nn_alive else 0.0)
            for pid, alive, cit, mil in ((0, 1, 4, p0_mil), (1, 1, 6, p1_mil), (2, nn_alive, nn_cities, nn_mil)):
                w.writerow({
                    "turn": t, "player": pid, "civ": f"CIV_{pid}", "alive": alive,
                    "cities": cit, "population": max(0, cit * 5), "production": 30.0 if alive else 0.0,
                    "science": 25.0 if alive else 0.0, "techs": int(t * 0.2), "workers": 1 if alive else 0,
                    "improved_plots": 4 if alive else 0, "happiness": -2.0 if pid == 2 else 10.0,
                    "wonders": 0, "military_units": 6 if alive else 0,
                    "military_might": mil, "score": 300.0 if alive else 0.0,
                })

    with (parent / f"{prefix}_cities.csv").open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["turn", "player", "name", "is_capital"])
        cw.writerow([1, 2, "MY_CAPITAL_CITY", 1])

    with (parent / f"{prefix}_events.csv").open("w", newline="", encoding="utf-8") as f:
        ew = csv.writer(f)
        ew.writerow(["turn", "type", "a", "b", "detail"])
        ew.writerow([65, "war", 2, 1, "declared"])
        ew.writerow([80, "war", 2, 0, "declared"])
        ew.writerow([95, "capture", 1, 2, "MY_CAPITAL_CITY"])
        ew.writerow([130, "victory", 1, -1, "victory_id=2"])


def _write_clean_nn_win_game(gdir: Path) -> None:
    """Clean NN Space Victory with healthy growth, 2 captures, and a 50t war WITH captures (not deadlocked)."""
    gdir.mkdir(parents=True, exist_ok=True)
    cols = [
        "turn", "player", "civ", "alive", "cities", "population", "production",
        "science", "techs", "workers", "improved_plots", "happiness", "wonders",
        "military_units", "military_might", "score",
    ]
    with (gdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in range(1, 241):
            w.writerow({
                "turn": t, "player": 0, "civ": "TXT_KEY_CIV_POLAND_SHORT_DESC", "alive": 1,
                "cities": 6, "population": 10 + t, "production": 300.0,
                "science": 600.0, "techs": int(t * 0.35), "workers": 9,
                "improved_plots": 10 + t, "happiness": 12.0, "wonders": 5,
                "military_units": 50, "military_might": 6000.0, "score": 2500.0,
            })
            w.writerow({
                "turn": t, "player": 1, "civ": "TXT_KEY_CIV_FRANCE_SHORT_DESC", "alive": 1,
                "cities": 4, "population": 50, "production": 150.0,
                "science": 250.0, "techs": int(t * 0.25), "workers": 4,
                "improved_plots": 40, "happiness": 8.0, "wonders": 2,
                "military_units": 20, "military_might": 2000.0, "score": 1100.0,
            })

    with (gdir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        ew = csv.writer(f)
        ew.writerow(["turn", "type", "a", "b", "detail"])
        ew.writerow([1, "found", 0, -1, "TXT_KEY_CITY_NAME_WARSAW"])
        ew.writerow([100, "war", 0, 1, "declared"])
        ew.writerow([120, "capture", 0, 1, "ORLEANS"])
        ew.writerow([140, "capture", 0, 1, "LYONS"])
        ew.writerow([150, "peace", 0, 1, "peace"])
        ew.writerow([240, "victory", 0, -1, "victory_id=1"])


class TestDebugGameplayForensics(unittest.TestCase):
    def test_continents_choke_all_csv_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gdir = Path(td) / "continents_m13_choke"
            _write_continents_choke_game(gdir)

            rep = dgf.run_forensics([gdir], seat=0)
            ov = rep["overall"]
            sa = ov["section_a_growth_stall"]
            sb = ov["section_b_closing_wonder"]
            sc = ov["section_c_war_survival"]
            sd = ov["section_d_failures"]

            self.assertEqual(ov["n_games"], 1)
            self.assertEqual(ov["n_csv_games"], 1)
            self.assertEqual(ov["n_losses"], 1)
            self.assertEqual(ov["true_vic_pct"], 0.0)

            # A. PopStallTurns%: T80..T250 => 171 eval turns; T120..T205 (86t) have dPop<=0 & hap==102>=5
            self.assertEqual(sa["pop_stall_turns_den"], 171)
            self.assertEqual(sa["pop_stall_turns_num"], 86)
            self.assertAlmostEqual(sa["pop_stall_turns_pct_pooled"], 100.0 * 86 / 171, places=5)

            # WastedHappinessMean on T>=80
            expected_wasted = (30 * 0.0 + 96 * 92.0 + 45 * 50.0) / 171.0
            self.assertAlmostEqual(sa["wasted_happiness_mean"], expected_wasted, places=5)

            # ImprovedPerPop & WorkersPerCity
            self.assertAlmostEqual(sa["workers_per_city"], 0.5, places=5)
            self.assertLess(sa["improved_per_pop"], 0.55)

            # ProdGapToWinner at T150 / T200 / End
            pg = sa["prod_gap_to_winner"]
            self.assertAlmostEqual(pg["T150_all"], 0.50, places=5)
            self.assertAlmostEqual(pg["T200_all"], 0.40, places=5)
            self.assertAlmostEqual(pg["End_all"], 0.30, places=5)

            for cp in ("T50", "T100", "T150", "T200", "End"):
                self.assertIn(cp, sa["curves_all"])
            self.assertAlmostEqual(sa["curves_all"]["T150"]["military_units"], 96.0, places=5)

            # B. Closing & Wonder-Trap
            self.assertAlmostEqual(sb["late_wonders_built_mean"], 15.0, places=5)
            self.assertEqual(sb["wonder_hoard_space_losses_count"], 1)
            self.assertAlmostEqual(sb["wonder_hoard_rate_pct_of_space_losses"], 100.0, places=5)
            self.assertEqual(sb["tech_lead_choke_count"], 1)
            self.assertAlmostEqual(sb["tech_lead_choke_rate_pct_of_games"], 100.0, places=5)
            self.assertEqual(sb["tech_lead_choke_source"], "csv_exact_T150_T170")
            self.assertEqual(sb["victory_breakdown_all"]["Space"], 1)
            self.assertAlmostEqual(sb["med_vic_turn_ai"], 250.0, places=5)
            self.assertIsNone(sb["med_vic_turn_nn"])

            # C. War & Survival: IdleArmy (T150..T250 = 101/250), DeadlockedWar (1/1 = 100%)
            self.assertEqual(sc["idle_army_turns"], 101)
            self.assertEqual(sc["alive_turns"], 250)
            self.assertAlmostEqual(sc["idle_army_rate_pct_turns"], 100.0 * 101 / 250, places=5)
            self.assertEqual(sc["nn_total_wars"], 1)
            self.assertEqual(sc["deadlocked_wars"], 1)
            self.assertAlmostEqual(sc["deadlocked_war_rate_pct_wars"], 100.0, places=5)
            self.assertEqual(sc["cap_fall_cause_all"]["survived"], 1)

            keys_hit = {item["key"] for item in sd["all_ranked"]}
            for expected_key in (
                "late_prod_pop_freeze",
                "wonder_hoarding",
                "tech_lead_choke",
                "idle_army",
                "deadlocked_war",
                "zero_conquest",
                "worker_tile_deficit",
                "wasted_happiness",
            ):
                self.assertIn(expected_key, keys_hit)

            md = dgf.render_markdown_report(rep)
            self.assertIn("PopStallTurns%", md)
            self.assertIn("TechLeadChokeRate%", md)
            self.assertIn("DeadlockedWarRate%", md)
            self.assertIn("T120->T205", md)

    def test_early_suicide_war_and_early_rush_prefix_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _write_early_suicide_and_rush_game(p, prefix="rush01")

            rep = dgf.run_forensics([p], seat=2)
            ov = rep["overall"]
            sa = ov["section_a_growth_stall"]
            sc = ov["section_c_war_survival"]
            sd = ov["section_d_failures"]

            self.assertEqual(ov["n_games"], 1)
            self.assertEqual(ov["n_losses"], 1)
            # Unhappy (-2.0) pop stall must NOT count toward happy PopStallTurns%!
            self.assertEqual(sa["pop_stall_turns_num"], 0)

            # 2 early NN DoWs (T65 @ 0.30x = suicide; T80 @ 0.75x = NOT suicide) -> 1/2 DoWs, 1/1 games
            self.assertEqual(sc["early_nn_dows"], 2)
            self.assertEqual(sc["early_suicide_wars"], 1)
            self.assertAlmostEqual(sc["early_suicide_war_rate_pct_games"], 100.0, places=5)
            self.assertAlmostEqual(sc["early_suicide_war_rate_pct_dows"], 50.0, places=5)

            self.assertEqual(sc["nn_total_wars"], 2)
            self.assertEqual(sc["deadlocked_wars"], 0)
            self.assertAlmostEqual(sc["deadlocked_war_rate_pct_wars"], 0.0, places=5)

            self.assertEqual(sc["cap_fall_cause_all"]["early_rush"], 1)
            self.assertAlmostEqual(sc["med_cap_fall_turn"], 95.0, places=5)

            keys_hit = {item["key"] for item in sd["all_ranked"]}
            self.assertIn("early_suicide_war", keys_hit)
            self.assertIn("capital_collapse", keys_hit)

    def test_clean_win_and_wars_csv_fallback_deadlock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_nn_win_game(root / "clean_win")

            g2 = root / "wars_csv_only"
            g2.mkdir()
            with (g2 / "summary.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "turn", "player", "alive", "cities", "population", "production",
                    "science", "techs", "happiness", "wonders", "military_units", "military_might", "score",
                ])
                for t in range(1, 161):
                    w.writerow([t, 0, 1, 3, 20 + t // 5, 50, 80, 20, 5, 1, 10, 500, 600])
                    w.writerow([t, 1, 1, 5, 40 + t // 4, 100, 150, 30, 10, 3, 20, 1000, 900])
            with (g2 / "events.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["turn", "type", "a", "b", "detail"])
                w.writerow([160, "victory", 1, -1, "victory_id=4"])
            with (g2 / "wars.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["turn", "a", "b"])
                for t in range(90, 141):
                    w.writerow([t, 0, 1])

            rep = dgf.run_forensics([root], seat=0)
            ov = rep["overall"]
            sb = ov["section_b_closing_wonder"]
            sc = ov["section_c_war_survival"]

            self.assertEqual(ov["n_games"], 2)
            self.assertEqual(ov["n_wins"], 1)
            self.assertEqual(ov["n_losses"], 1)
            self.assertAlmostEqual(sb["med_vic_turn_nn"], 240.0, places=5)
            self.assertAlmostEqual(sb["med_vic_turn_ai"], 160.0, places=5)
            self.assertEqual(sc["nn_total_wars"], 2)
            self.assertEqual(sc["deadlocked_wars"], 1)
            self.assertAlmostEqual(sc["deadlocked_war_rate_pct_wars"], 50.0, places=5)
            self.assertEqual(sc["idle_army_turns"], 0)

    def test_combined_jsonl_and_csv_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_root = root / "csvs"
            job_id = "suite__King100__s1_pangaea__seat0__A1_ArmA"
            _write_continents_choke_game(csv_root / job_id)

            jsonl_p = root / "eval_records.jsonl"
            rec1 = {
                "job_id": job_id,
                "block": "King100",
                "arm_role": "A1",
                "arm_name": "ArmA",
                "map_label": "Pangaea",
                "seed": 1,
                "pair_key": "s1_pangaea",
                "seat_swap": "seat0",
                "nn_mask": "0x01",
                "outcome_status": "engine_victory",
                "winner_player": 2,
                "victory_id": 1,
                "victory_type": "Space Race",
                "nn_won_true_vic": False,
                "nn_won_time_vic": False,
                "nn_won_score_vic": False,
                "nn_won_score": False,
                "nn_won_vts": False,
                "end_turn": 250,
                "engine_victory_turn": 250,
                "nn_victory_turn": None,
                "c100_nn": 4.0, "c100_opp": 7.0,
                "w100_nn": 2.0, "w100_opp": 6.0,
                "p100_nn": 80.0, "p100_opp": 150.0,
                "won_nn": 21.0, "won_opp": 3.0,
                "nn_caps": 0, "nn_lost": 0,
                "nn_alive_at_end": True, "nn_eliminated": False,
                "nn_survived_t150": True, "nn_survived_t250": True,
                "nn_capital_fell": False, "nn_capital_fall_turn": None,
            }
            rec2 = dict(rec1)
            rec2["job_id"] = "suite__King100__s1_pangaea__seat0__A2_ArmB"
            rec2["arm_role"] = "A2"
            rec2["arm_name"] = "ArmB"
            rec2["nn_won_true_vic"] = True
            rec2["nn_won_score_vic"] = True
            rec2["winner_player"] = 0
            rec2["nn_victory_turn"] = 235
            rec2["end_turn"] = 235
            rec2["won_nn"] = 5.0
            rec2["nn_caps"] = 2

            jsonl_p.write_text(json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n", encoding="utf-8")

            rep = dgf.run_forensics([jsonl_p, csv_root], compare=("ArmA", "ArmB"))
            self.assertEqual(rep["meta"]["total_games"], 2)
            self.assertEqual(rep["meta"]["csv_enriched_jsonl"], 1)
            self.assertEqual(rep["meta"]["csv_games"], 1)
            self.assertEqual(rep["overall"]["section_a_growth_stall"]["pop_stall_turns_num"], 86)
            self.assertEqual(rep["overall"]["section_c_war_survival"]["deadlocked_wars"], 1)
            self.assertIsNotNone(rep["comparison"])
            self.assertEqual(len(rep["comparison"]["cohorts"]), 1)
            self.assertAlmostEqual(rep["comparison"]["cohorts"][0]["true_vic_delta"], 100.0, places=5)

    def test_real_wave2_840_games_jsonl_cli(self) -> None:
        w2 = CIV_ROOT / "experiments" / "wave2_fiveway_t600_records.jsonl"
        if not w2.is_file():
            self.skipTest("wave2_fiveway_t600_records.jsonl not present locally")

        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "wave2_forensics.md"
            out_json = Path(td) / "wave2_forensics.json"
            rc = dgf.main([
                "--input", str(w2),
                "--compare", "M12_base", "W2_Arm1_Ctrl",
                "--out-md", str(out_md),
                "--out-json", str(out_json),
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["total_games"], 840)
            self.assertLess(data["meta"]["elapsed_sec"], 2.0)
            self.assertEqual(len(data["meta"]["cohorts"]), 5)
            self.assertEqual(len(data["meta"]["arms"]), 5)
            self.assertEqual(len(data["cohort_arm_table"]), 25)
            self.assertEqual(len(data["overall"]["section_d_failures"]["top5"]), 5)
            self.assertEqual(len(data["comparison"]["cohorts"]), 5)

            cf = data["overall"]["section_c_war_survival"]["cap_fall_cause_all"]
            self.assertEqual(sum(cf.values()), 840)

            vb = data["overall"]["section_b_closing_wonder"]["victory_breakdown_all"]
            self.assertEqual(sum(vb.values()), 840)


if __name__ == "__main__":
    unittest.main()
