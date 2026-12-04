#!/usr/bin/env python3
"""Unit tests for Bug-Hunting Council P0/P1 fixes (eval_chains, beast_fast_eval, C++ headers/patch)."""
from __future__ import annotations

import builtins
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.eval import beast_fast_eval as bfe
from civ_ai.civ5.eval import eval_chains as ec
from civ_ai.civ5.training.dataset import compute_vts_winner_from_summary as canonical_vts


def _write_fake_cvnn(path: Path, version: int = 3) -> None:
    magic = ec.CVN3_MAGIC if version == 3 else ec.CVNN_MAGIC
    path.write_bytes(struct.pack("<3I", magic, version, 7) + b"\x00" * 32)


def _write_synthetic_game(
    gdir: Path,
    *,
    stdout_text: str,
    mask: str = ec.EVEN_MASK,
    score_winner: int = 0,
    vts_winner: int = 1,
) -> None:
    gdir.mkdir(parents=True, exist_ok=True)
    job = {
        "seed": 1000,
        "map": "Pangaea.lua",
        "pair_key": "s1000_pangaea",
        "side": "e",
        "player_a": "cand",
        "player_b": "r3_baseline",
        "env": {"CIV5_NN_MASK": mask},
    }
    (gdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (gdir / "rc").write_text("0\n", encoding="utf-8")
    (gdir / "stdout.txt").write_text(stdout_text, encoding="utf-8")
    (gdir / "events.csv").write_text("turn,type,a,a_civ,b,b_civ,detail\n", encoding="utf-8")

    # Make score_winner lead on raw score (via wonders) while vts_winner dominates real empire stats
    header = "turn,player,civ,alive,cities,population,production,score,techs,gold,gold_per_turn,science,military_might,happiness,wonders"
    rows = [header]
    for pid in range(4):
        sc = 900 if pid == score_winner else 500
        if pid == vts_winner:
            rows.append(f"200,{pid},Civ{pid},1,10,120,250,{sc},45,500,50,350,1800,10,0")
        else:
            rows.append(f"200,{pid},Civ{pid},1,3,25,40,{sc},20,500,10,60,300,5,12")
    (gdir / "summary.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _load_standalone_eval_chains():
    """Import eval_chains.py in isolation with `dataset.py` blocked to exercise the standalone VTS fallback."""
    real_import = builtins.__import__

    def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "civ_ai.civ5.training.dataset" or name.endswith(".training.dataset"):
            raise ImportError("forced standalone fallback")
        return real_import(name, globals, locals, fromlist, level)

    spec = importlib.util.spec_from_file_location(
        "_eval_chains_standalone_test",
        _SRC_ROOT / "civ_ai" / "civ5" / "eval" / "eval_chains.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(builtins, "__import__", side_effect=_blocked_import):
        spec.loader.exec_module(mod)
    return mod


class TestEvalChainsBugCouncilFixes(unittest.TestCase):
    def test_true_victory_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # vic_id=0 (Time): NOT a true victory -> VTS overrides score leader
            g_time = root / "time_vic"
            _write_synthetic_game(
                g_time,
                stdout_text="game over on turn 500: winning team 0, victory type 0\n",
                score_winner=0,
                vts_winner=1,
            )
            res_time = ec.parse_game_result(g_time)
            self.assertIsNotNone(res_time)
            self.assertEqual(res_time["victory_type"], "Time")
            self.assertFalse(res_time["is_true_victory"])
            self.assertEqual(res_time["vts_winner_pid"], 1)

            # vic_id=-1 (NO_VICTORY): mapped to Score/TurnLimit, NOT true victory
            g_neg = root / "neg_vic"
            _write_synthetic_game(
                g_neg,
                stdout_text="game over on turn 200: winning team 0, victory type -1\n",
                score_winner=0,
                vts_winner=1,
            )
            res_neg = ec.parse_game_result(g_neg)
            self.assertIsNotNone(res_neg)
            self.assertEqual(res_neg["victory_type"], "Score/TurnLimit")
            self.assertFalse(res_neg["is_true_victory"])
            self.assertEqual(res_neg["vts_winner_pid"], 1)

            # vic_id=2 (Domination) with win_team=0: IS a true victory -> keeps win_team=0
            g_dom = root / "dom_vic"
            _write_synthetic_game(
                g_dom,
                stdout_text="game over on turn 175: winning team 0, victory type 2\n",
                score_winner=0,
                vts_winner=1,
            )
            res_dom = ec.parse_game_result(g_dom)
            self.assertIsNotNone(res_dom)
            self.assertEqual(res_dom["victory_type"], "Domination")
            self.assertTrue(res_dom["is_true_victory"])
            self.assertEqual(res_dom["vts_winner_pid"], 0)

            # win_team=-1 even with vic_id=1: NOT a true victory
            g_no_team = root / "no_team"
            _write_synthetic_game(
                g_no_team,
                stdout_text="game over on turn 200: winning team -1, victory type 1\n",
                score_winner=0,
                vts_winner=1,
            )
            res_nt = ec.parse_game_result(g_no_team)
            self.assertIsNotNone(res_nt)
            self.assertFalse(res_nt["is_true_victory"])
            self.assertEqual(res_nt["vts_winner_pid"], 1)

            # Normal turn-limit (no game over line)
            g_trunc = root / "trunc"
            _write_synthetic_game(
                g_trunc,
                stdout_text="simulated 200 turns (turn 0 -> 200)\n",
                score_winner=0,
                vts_winner=1,
            )
            res_tr = ec.parse_game_result(g_trunc)
            self.assertIsNotNone(res_tr)
            self.assertEqual(res_tr["victory_type"], "Score/TurnLimit")
            self.assertFalse(res_tr["is_true_victory"])
            self.assertEqual(res_tr["vts_winner_pid"], 1)

    def test_standalone_vts_bankruptcy_ramp_matches_dataset(self) -> None:
        standalone = _load_standalone_eval_chains()
        # Sweep gold/gpt edge cases: slight deficit (-1, -3), mid deficit (-13), severe (-23, -40), positive gold
        for gold, gpt in (
            (100.0, -25.0),
            (0.0, -1.0),
            (0.0, -3.0),
            (0.0, -8.0),
            (0.0, -13.0),
            (0.0, -23.0),
            (0.0, -40.0),
            (-10.0, 5.0),
        ):
            rows = [
                {
                    "turn": 200, "player": 0, "alive": 1,
                    "cities": 5, "population": 50, "production": 100,
                    "techs": 30, "science": 150, "military_might": 600,
                    "happiness": 5, "gold": gold, "gold_per_turn": gpt,
                },
                {
                    "turn": 200, "player": 1, "alive": 1,
                    "cities": 5, "population": 50, "production": 100,
                    "techs": 30, "science": 150, "military_might": 600,
                    "happiness": 5, "gold": 200.0, "gold_per_turn": 20.0,
                },
            ]
            got = standalone.compute_vts_winner_from_summary(rows)
            ref = canonical_vts(rows)
            self.assertTrue(got["vts_valid"])
            self.assertAlmostEqual(got["vts_raw"][0], ref["vts_raw"][0], places=6, msg=f"gold={gold}, gpt={gpt}")
            self.assertAlmostEqual(got["vts_raw"][1], ref["vts_raw"][1], places=6, msg=f"gold={gold}, gpt={gpt}")

        # Specifically confirm no binary -0.20 cliff at gold=0, gpt=-1
        rows_mild = [
            {
                "turn": 200, "player": 0, "alive": 1,
                "cities": 5, "population": 50, "production": 100,
                "techs": 30, "science": 150, "military_might": 600,
                "happiness": 5, "gold": 0.0, "gold_per_turn": -1.0,
            },
            {
                "turn": 200, "player": 1, "alive": 1,
                "cities": 5, "population": 50, "production": 100,
                "techs": 30, "science": 150, "military_might": 600,
                "happiness": 5, "gold": 100.0, "gold_per_turn": 10.0,
            },
        ]
        res_mild = standalone.compute_vts_winner_from_summary(rows_mild)
        self.assertAlmostEqual(res_mild["vts_raw"][0], 0.0, places=6)

    def test_fair_prince_handicap_not_exported(self) -> None:
        maps = [ec.normalize_map_name("pangaea")]
        for h in ("HANDICAP_PRINCE", "prince", "Prince"):
            jobs = ec.build_mirror_pair_jobs(
                pairs=1, seed0=100, turns=200, maps=maps,
                player_a="a", player_b="b", weights_a=Path("a.cvnn"),
                opp_handicap=h, handicap_pct=50,
            )
            for j in jobs:
                self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP", j["env"])
                self.assertNotIn("CIV5_NN_OPPONENT_HANDICAP_PCT", j["env"])
                self.assertEqual(j["opp_handicap"], "HANDICAP_PRINCE")

        jobs_king = ec.build_mirror_pair_jobs(
            pairs=1, seed0=100, turns=200, maps=maps,
            player_a="a", player_b="b", weights_a=Path("a.cvnn"),
            opp_handicap="king", handicap_pct=50,
        )
        for j in jobs_king:
            self.assertEqual(j["env"]["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_KING")
            self.assertEqual(j["env"]["CIV5_NN_OPPONENT_HANDICAP_PCT"], "50")

    def test_econ_weights_and_rung1_rung3_specialist_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "cand.cvnn"
            opp = root / "opp.cvnn"
            league_dir = root / "league"
            league_dir.mkdir()
            champ = league_dir / "champ_m8.cvnn"
            _write_fake_cvnn(cand, version=3)
            _write_fake_cvnn(opp, version=3)
            _write_fake_cvnn(champ, version=3)

            tact = root / "tact.cvnn"
            diplo = root / "diplo.cvnn"
            civics = root / "civics.cvnn"
            econ = root / "econ.cvnn"
            for p in (tact, diplo, civics, econ):
                p.write_bytes(b"dummy")

            # Verify Rung 1 H2H defaults specialists_all_seats=True & wires --econ-weights
            captured_r1 = []
            with mock.patch.object(ec, "run_job_batch", side_effect=lambda jobs, *a, **kw: (captured_r1.extend(jobs), (len(jobs), 0))[1]):
                ec.main([
                    "--rung", "1",
                    "--candidate", str(cand),
                    "--opponent", str(opp),
                    "--tactical-weights", str(tact),
                    "--diplo-weights", str(diplo),
                    "--civics-weights", str(civics),
                    "--econ-weights", str(econ),
                    "--pairs", "1",
                    "--maps", "pangaea",
                    "--out", str(root / "out_r1"),
                ])
            self.assertEqual(len(captured_r1), 2)
            for j in captured_r1:
                self.assertEqual(j["env"]["CIV5_ECON_NN_WEIGHTS"], str(econ))
                self.assertEqual(j["env"]["CIV5_ECON_NN_MODE"], "greedy")
                self.assertEqual(j["env"]["CIV5_ECON_NN_MASK"], ec.ALL_SEATS_MASK)
                self.assertEqual(j["env"]["CIV5_TACTICAL_NN_MASK"], ec.ALL_SEATS_MASK)
                self.assertEqual(j["env"]["CIV5_DIPLO_NN_MASK"], ec.ALL_SEATS_MASK)
                self.assertEqual(j["env"]["CIV5_CIVICS_NN_MASK"], ec.ALL_SEATS_MASK)

            # Verify Rung 3 passes identical specialist weights (incl. econ) to ALL entries in Step 1 & Step 2
            captured_r3 = []
            with mock.patch.object(ec, "run_job_batch", side_effect=lambda jobs, *a, **kw: (captured_r3.extend(jobs), (len(jobs), 0))[1]):
                ec.main([
                    "--rung", "3",
                    "--candidate", str(cand),
                    "--league-dir", str(league_dir),
                    "--tactical-weights", str(tact),
                    "--diplo-weights", str(diplo),
                    "--civics-weights", str(civics),
                    "--econ-weights", str(econ),
                    "--pairs", "1",
                    "--maps", "pangaea",
                    "--out", str(root / "out_r3"),
                ])
            # 2 entries vs r3_baseline (4 games) + 1 H2H matchup cand vs champ (2 games) = 6 games
            self.assertEqual(len(captured_r3), 6)
            step1_jobs = [j for j in captured_r3 if j["player_b"] == "r3_baseline"]
            step2_jobs = [j for j in captured_r3 if j["player_b"] != "r3_baseline"]
            self.assertEqual(len(step1_jobs), 4)
            self.assertEqual(len(step2_jobs), 2)
            for j in step1_jobs:
                # Both cand AND champ_m8 get identical specialist weights
                self.assertEqual(j["env"]["CIV5_TACTICAL_NN_WEIGHTS"], str(tact))
                self.assertEqual(j["env"]["CIV5_DIPLO_NN_WEIGHTS"], str(diplo))
                self.assertEqual(j["env"]["CIV5_CIVICS_NN_WEIGHTS"], str(civics))
                self.assertEqual(j["env"]["CIV5_ECON_NN_WEIGHTS"], str(econ))
            for j in step2_jobs:
                # H2H matchup gets identical specialist weights on ALL seats
                self.assertEqual(j["env"]["CIV5_TACTICAL_NN_WEIGHTS"], str(tact))
                self.assertEqual(j["env"]["CIV5_DIPLO_NN_WEIGHTS"], str(diplo))
                self.assertEqual(j["env"]["CIV5_CIVICS_NN_WEIGHTS"], str(civics))
                self.assertEqual(j["env"]["CIV5_ECON_NN_WEIGHTS"], str(econ))
                self.assertEqual(j["env"]["CIV5_TACTICAL_NN_MASK"], ec.ALL_SEATS_MASK)
                self.assertEqual(j["env"]["CIV5_ECON_NN_MASK"], ec.ALL_SEATS_MASK)


class TestBeastFastEvalFixes(unittest.TestCase):
    def test_solo_1v5_rotates_all_6_seats_per_map(self) -> None:
        suite = {
            "name": "solo_fair",
            "candidate": "weights/cand.cvnn",
            "tactical_weights": "weights/tact.cvnn",
            "econ_weights": "weights/econ.cvnn",
            "maps": "pangaea,continents,archipelago",
            "pairs": 9,  # 3 pairs per map = 6 games per map -> seats 0..5 once each per map
            "seed0": 1000,
            "turns": 200,
            "solo_1v5": True,
        }
        jobs = bfe.build_suite_jobs(suite, default_binary="civ5-headless")
        self.assertEqual(len(jobs), 18)
        self.assertEqual(len({j["job_id"] for j in jobs}), 18)

        seats_by_map = {}
        for j in jobs:
            mask = int(j["env"]["CIV5_NN_MASK"], 0)
            self.assertEqual(bin(mask).count("1"), 1)
            seat = mask.bit_length() - 1
            seats_by_map.setdefault(j["map_label"], []).append(seat)
            # specialists_all is False here -> specialist masks match solo seat mask
            self.assertEqual(j["env"]["CIV5_TACTICAL_NN_MASK"], j["env"]["CIV5_NN_MASK"])
            self.assertEqual(j["env"]["CIV5_ECON_NN_MASK"], j["env"]["CIV5_NN_MASK"])

        for m in ("Pangaea", "Continents", "Archipelago"):
            self.assertEqual(sorted(seats_by_map[m]), [0, 1, 2, 3, 4, 5], f"Map {m} must cover all 6 seats evenly")

    def test_solo_1v5_preserves_specialists_all_seats_mask(self) -> None:
        suite = {
            "name": "solo_spec_all",
            "candidate": "weights/cand.cvnn",
            "tactical_weights": "weights/tact.cvnn",
            "diplo_weights": "weights/diplo.cvnn",
            "civics_weights": "weights/civics.cvnn",
            "econ_weights": "weights/econ.cvnn",
            "maps": "pangaea,continents,archipelago",
            "pairs": 3,
            "solo_1v5": True,
            "specialists_all_seats": True,
        }
        jobs = bfe.build_suite_jobs(suite, default_binary="civ5-headless")
        for j in jobs:
            self.assertEqual(bin(int(j["env"]["CIV5_NN_MASK"], 0)).count("1"), 1)
            for mk in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK", "CIV5_ECON_NN_MASK"):
                self.assertEqual(j["env"][mk], ec.ALL_SEATS_MASK)


class TestCppBugCouncilContracts(unittest.TestCase):
    def test_cpp_headers_have_fp_contract_and_guards(self) -> None:
        civics_h = (_PROJECT_ROOT / "cpp" / "policy" / "CivCivicsFaithPolicy.h").read_text(encoding="utf-8")
        minor_h = (_PROJECT_ROOT / "cpp" / "policy" / "CivCoEvMinorPolicy.h").read_text(encoding="utf-8")
        for hdr in (civics_h, minor_h):
            self.assertIn("#pragma STDC FP_CONTRACT OFF", hdr)
            self.assertIn("ClampF(v, -1e6f, 1e6f)", hdr)
            self.assertIn("std::isnan(v)", hdr)
        self.assertIn("#ifdef MOD_BALANCE_VP", civics_h)
        self.assertIn("GD_INT_GET(UNHAPPY_THRESHOLD)", civics_h)

    def test_bugcouncil_diff_contains_all_p0_fixes(self) -> None:
        diff_txt = (_PROJECT_ROOT / "cpp" / "patches" / "w11_bugcouncil_p0_fixes.diff").read_text(encoding="utf-8")
        for needle in (
            "diff --git a/host/main.cpp",
            "ResetPlanMemory()",
            "victory_id=%d",
            "game.setHandicapType(handicap);",
            "diff --git a/CvGameCoreDLL_Expansion2/CvCityStrategyAI.cpp",
            "isVisible(eMyTeam)",
            "diff --git a/CvGameCoreDLL_Expansion2/CvDiplomacyAI.cpp",
            "SetPlayerApproachValue(ePlayer, eApproach, iHi + 1)",
            "-				SetCivStrategicApproach(ePlayer, eApproach);",
            "tgtRevealed",
            "diff --git a/CvGameCoreDLL_Expansion2/CvMilitaryAI.cpp",
            "reverseTarget.m_iApproachScore > 0",
            "diff --git a/CvGameCoreDLL_Expansion2/CvPlayer.cpp",
            "kMyTeam.isHasMet(kOther.getTeam())",
            "diff --git a/CvGameCoreDLL_Expansion2/CvTacticalAI.cpp",
            "tactPol.GetMode() == CivTacticalNN::MODE_SAMPLE",
        ):
            self.assertIn(needle, diff_txt, f"Missing expected patch hunk: {needle}")


if __name__ == "__main__":
    unittest.main()
