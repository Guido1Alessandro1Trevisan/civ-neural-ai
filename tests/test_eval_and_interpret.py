#!/usr/bin/env python3
"""Fast unit tests for the 3-Rung Evaluation Chain and Behavioral Interpretability Suite."""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.eval.eval_chains import (  # noqa: E402
    CVNN_MAGIC,
    EVEN_MASK,
    ODD_MASK,
    aggregate_rung1,
    aggregate_rung2,
    aggregate_rung3,
    build_mirror_pair_jobs,
    compute_paired_gsprt,
    fit_bradley_terry_elo,
    inspect_cvnn_header,
    main as eval_main,
    normalize_map_name,
    render_markdown_report,
)
from civ_ai.civ5.eval.interpret import (  # noqa: E402
    analyze_directory,
    main as interpret_main,
)
from civ_ai.civ5.training.dataset import (  # noqa: E402
    TRAJ_HEADER_STRUCT_V2,
    write_cvtraj_v2_record,
)
from civ_ai.civ5.models.major_v2 import (  # noqa: E402
    D_C,
    D_M,
    D_S,
    D_Z,
    NUM_HOOKS,
)


def _write_synthetic_game(
    gdir: Path,
    seed: int,
    map_lua: str,
    side: str,
    nn_won: bool,
    captures: int = 2,
    victory_id: Optional[int] = None,
    player_a: str = "cand_v2",
    player_b: str = "r3_baseline",
    opp_handicap: str = "HANDICAP_PRINCE",
) -> None:
    """Create synthetic headless game artifacts (`job.json`, `summary.csv`, `events.csv`, `stdout.txt`, `rc`)."""
    gdir.mkdir(parents=True, exist_ok=True)
    mask = EVEN_MASK if side == "e" else ODD_MASK
    job = {
        "seed": seed,
        "map": map_lua,
        "turns": 200,
        "pair_key": f"s{seed}_{Path(map_lua).stem.lower()}",
        "side": side,
        "player_a": player_a,
        "player_b": player_b,
        "opp_handicap": opp_handicap,
        "env": {
            "CIV5_NN_MASK": mask,
            "CIV5_NN_OPPONENT_HANDICAP": opp_handicap if opp_handicap != "HANDICAP_PRINCE" else "",
        },
    }
    (gdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (gdir / "rc").write_text("0\n", encoding="utf-8")

    # 4 major civs: 0,2 are EVEN (mask 0x55555555); 1,3 are ODD (mask 0xAAAAAAAA)
    nn_is_even = side == "e"
    nn_scores = (900, 750) if nn_won else (500, 480)
    opp_scores = (520, 490) if nn_won else (920, 780)
    scores = [
        nn_scores[0] if nn_is_even else opp_scores[0],
        opp_scores[0] if nn_is_even else nn_scores[0],
        nn_scores[1] if nn_is_even else opp_scores[1],
        opp_scores[1] if nn_is_even else nn_scores[1],
    ]
    winner_pid = int(np.argmax(scores))

    lines = ["turn,player,civ,alive,cities,population,units,score,techs,policies,gold,gold_per_turn,science,land,military_might,wonders,wars"]
    for pid in range(4):
        lines.append(f"200,{pid},Civ{pid},1,5,40,12,{scores[pid]},30,10,500,25,120,40,300,2,1")
    (gdir / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ev_lines = ["turn,type,a,a_civ,b,b_civ,detail"]
    for c_i in range(captures):
        ev_lines.append(f"{100 + c_i},capture,0,Civ0,1,Civ1,City{c_i}")
    (gdir / "events.csv").write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

    if victory_id is not None:
        (gdir / "stdout.txt").write_text(
            f"game over on turn 185: winning team {winner_pid}, victory type {victory_id}\n",
            encoding="utf-8",
        )
    else:
        (gdir / "stdout.txt").write_text("simulated 200 turns\n", encoding="utf-8")


class TestEvalChains(unittest.TestCase):
    def test_handicap_eval_diff_contract(self) -> None:
        diff_path = _PROJECT_ROOT / "cpp" / "patches" / "handicap_eval.diff"
        self.assertTrue(diff_path.exists(), "handicap_eval.diff must exist")
        txt = diff_path.read_text(encoding="utf-8")
        self.assertIn("CIV5_NN_OPPONENT_HANDICAP", txt)
        self.assertIn("ISHUMAN_HANDICAP", txt)
        self.assertIn("host/main.cpp", txt)
        self.assertIn("CvGameCoreDLL_Expansion2/CvPlayer.cpp", txt)

    def test_paired_gsprt_matches_formula(self) -> None:
        # 40 pair wins, 4 draws, 2 losses -> strongly positive LLR > a_bound (2.9444), ACCEPT_H1
        res = compute_paired_gsprt(40, 4, 2)
        self.assertEqual(res["n_pairs"], 46)
        self.assertEqual(res["decision"], "ACCEPT_H1")
        self.assertGreater(res["llr"], res["a_bound"])

        # 0 wins, 2 draws, 40 losses -> ACCEPT_H0
        res_lo = compute_paired_gsprt(0, 2, 40)
        self.assertEqual(res_lo["decision"], "ACCEPT_H0")
        self.assertLess(res_lo["llr"], res_lo["b_bound"])

        # Empty -> CONTINUE
        res_0 = compute_paired_gsprt(0, 0, 0)
        self.assertEqual(res_0["decision"], "CONTINUE")
        self.assertEqual(res_0["llr"], 0.0)

    def test_rung1_and_rung2_aggregation_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Rung 1: 6 mirror pairs across Pangaea, Continents, Archipelago
            r1 = out / "rung1"
            maps = [("Pangaea.lua", True, True, 2), ("Continents.lua", True, False, 1), ("Archipelago.lua", True, True, None)]
            for idx, (mlua, win_e, win_o, vic_id) in enumerate(maps):
                for rep in range(2):
                    seed = 1000 + idx * 10 + rep
                    slug = Path(mlua).stem.lower()
                    _write_synthetic_game(r1 / f"s{seed}_{slug}_e", seed, mlua, "e", win_e, captures=3, victory_id=vic_id)
                    _write_synthetic_game(r1 / f"s{seed}_{slug}_o", seed, mlua, "o", win_o, captures=1, victory_id=vic_id)

            r1_res = aggregate_rung1(r1)
            self.assertEqual(r1_res["overall"]["games"], 12)
            self.assertEqual(r1_res["overall"]["nn_wins"], 10)
            self.assertAlmostEqual(r1_res["overall"]["win_rate"], 10 / 12, places=3)
            self.assertAlmostEqual(r1_res["overall"]["captures_per_game"], 2.0, places=3)
            self.assertEqual(set(r1_res["by_map"].keys()), {"Pangaea", "Continents", "Archipelago"})
            self.assertEqual(r1_res["by_map"]["Pangaea"]["victory_breakdown"].get("Domination"), 4)
            self.assertEqual(r1_res["by_map"]["Continents"]["victory_breakdown"].get("Space Race"), 4)
            self.assertEqual(r1_res["by_map"]["Archipelago"]["victory_breakdown"].get("Score/TurnLimit"), 4)

            # Rung 2: Handicap ladder (King -> Deity)
            r2 = out / "rung2"
            tiers = [
                ("HANDICAP_KING", True, True),
                ("HANDICAP_EMPEROR", True, False),
                ("HANDICAP_IMMORTAL", False, True),
                ("HANDICAP_DEITY", False, False),
            ]
            for h_name, we, wo in tiers:
                slug = h_name.replace("HANDICAP_", "").lower()
                _write_synthetic_game(r2 / slug / "s2000_pangaea_e", 2000, "Pangaea.lua", "e", we, opp_handicap=h_name)
                _write_synthetic_game(r2 / slug / "s2000_pangaea_o", 2000, "Pangaea.lua", "o", wo, opp_handicap=h_name)

            r2_res = aggregate_rung2(r2)
            self.assertAlmostEqual(r2_res["by_handicap"]["HANDICAP_KING"]["overall"]["win_rate"], 1.0)
            self.assertAlmostEqual(r2_res["by_handicap"]["HANDICAP_EMPEROR"]["overall"]["win_rate"], 0.5)
            self.assertAlmostEqual(r2_res["by_handicap"]["HANDICAP_DEITY"]["overall"]["win_rate"], 0.0)

            # Verify job builder sets CIV5_NN_OPPONENT_HANDICAP cleanly
            jobs = build_mirror_pair_jobs(
                pairs=2,
                seed0=500,
                turns=150,
                maps=[normalize_map_name("pangaea"), normalize_map_name("archipelago")],
                player_a="v2_final",
                player_b="r3_deity",
                weights_a=Path("/tmp/fake.cvnn"),
                opp_handicap="HANDICAP_DEITY",
            )
            self.assertEqual(len(jobs), 4)
            self.assertEqual(jobs[0]["env"]["CIV5_NN_OPPONENT_HANDICAP"], "HANDICAP_DEITY")
            self.assertEqual(jobs[0]["env"]["CIV5_NN_MASK"], EVEN_MASK)
            self.assertEqual(jobs[1]["env"]["CIV5_NN_MASK"], ODD_MASK)

            # CLI --aggregate-only produces eval_report.json and eval_report.md
            rc = eval_main(["--rung", "all", "--out", str(out), "--aggregate-only"])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "eval_report.json").exists())
            self.assertTrue((out / "eval_report.md").exists())
            md = (out / "eval_report.md").read_text(encoding="utf-8")
            self.assertIn("Rung 1", md)
            self.assertIn("Rung 2", md)

    def test_rung3_bradley_terry_elo_and_cvnn_header(self) -> None:
        # Synthetic matches from known true Elo: v2_final=1700, v2_mid=1600, r3_baseline=1500, v1_exp2=1550
        true_elo = {"r3_baseline": 1500.0, "v1_exp2": 1550.0, "v2_mid": 1600.0, "v2_final": 1700.0}
        rng = np.random.default_rng(123)
        players = list(true_elo.keys())
        records = []
        for i in range(len(players)):
            for j in range(i + 1, len(players)):
                pa, pb = players[i], players[j]
                p_win = 1.0 / (1.0 + 10.0 ** ((true_elo[pb] - true_elo[pa]) / 400.0))
                for _ in range(300):
                    win = 1.0 if rng.random() < p_win else 0.0
                    records.append((pa, pb, win))

        bt = fit_bradley_terry_elo(records, anchor="r3_baseline", anchor_elo=1500.0, n_bootstrap=200, seed=7)
        by_name = {r["name"]: r for r in bt["ratings"]}
        self.assertAlmostEqual(by_name["r3_baseline"]["elo"], 1500.0, places=1)
        # Ordering must match ground truth strictly
        self.assertGreater(by_name["v2_final"]["elo"], by_name["v2_mid"]["elo"])
        self.assertGreater(by_name["v2_mid"]["elo"], by_name["v1_exp2"]["elo"])
        self.assertGreater(by_name["v1_exp2"]["elo"], by_name["r3_baseline"]["elo"])
        # Ground truth Elo should lie inside (or very close to) 95% CI
        for name, te in true_elo.items():
            if name == "r3_baseline":
                continue
            self.assertLessEqual(by_name[name]["ci95_low"], te + 25.0)
            self.assertGreaterEqual(by_name[name]["ci95_high"], te - 25.0)
            self.assertLess(by_name[name]["ci95_low"], by_name[name]["ci95_high"])

        # Synthetic .cvnn v1 vs v2 header inspection
        with tempfile.TemporaryDirectory() as tmp:
            p_v1 = Path(tmp) / "v1_test.cvnn"
            p_v2 = Path(tmp) / "v2_test.cvnn"
            p_v1.write_bytes(struct.pack("<3I", CVNN_MAGIC, 1, 4) + b"\x00" * 64)
            p_v2.write_bytes(struct.pack("<3I", CVNN_MAGIC, 2, 7) + b"\x00" * 64)
            h1 = inspect_cvnn_header(p_v1)
            h2 = inspect_cvnn_header(p_v2)
            self.assertTrue(h1["valid"] and h1["version"] == 1 and h1["num_hooks"] == 4)
            self.assertTrue(h2["valid"] and h2["version"] == 2 and h2["num_hooks"] == 7)

            # Aggregate Rung 3 directory
            r3_dir = Path(tmp) / "rung3"
            _write_synthetic_game(r3_dir / "v2_final_vs_r3" / "s1_pangaea_e", 1, "Pangaea.lua", "e", True, player_a="v2_final", player_b="r3_baseline")
            _write_synthetic_game(r3_dir / "v2_final_vs_r3" / "s1_pangaea_o", 1, "Pangaea.lua", "o", True, player_a="v2_final", player_b="r3_baseline")
            r3_res = aggregate_rung3(r3_dir, skipped_notes=["test note"])
            self.assertEqual(len(r3_res["ratings"]), 2)
            md = render_markdown_report({"candidate": "v2_final", "maps": ["Pangaea"], "rung3": r3_res})
            self.assertIn("v2_final", md)
            self.assertIn("test note", md)


class TestBehavioralInterpretability(unittest.TestCase):
    def _generate_synthetic_traj_dir(self, root: Path, override_bias: float = 0.7) -> None:
        """Write synthetic v2 `.cvtraj` files (20B TrajHeader contract) + `summary.csv` / `wars.csv`."""
        rng = np.random.default_rng(2026)
        assert TRAJ_HEADER_STRUCT_V2.size == 20

        # 4 iconic civs across 4 games (16 player-episodes total)
        civ_specs = [
            # (civ_id, z_primary_idx, cities_n, coastal, naval, wars, wonders, techs)
            (43, 4, 1.0, 0.95, 0.45, 0.0, 4.0, 28.0),  # Venice (1 city, coastal, diplo/gold, wonders)
            (44, 0, 6.0, 0.15, 0.05, 3.0, 0.5, 22.0),  # Zulu (wide warmonger)
            (5,  2, 5.0, 0.85, 0.65, 1.5, 1.5, 26.0),  # England (naval raider)
            (25, 1, 3.0, 0.35, 0.10, 0.2, 3.5, 38.0),  # Korea (science turtle)
        ]

        for g_idx in range(4):
            gdir = root / f"game_{g_idx}"
            gdir.mkdir(parents=True, exist_ok=True)
            traj_path = gdir / "traj.cvtraj"

            sum_lines = ["turn,player,civ,alive,cities,population,units,score,techs,policies,gold,gold_per_turn,science,land,military_might,wonders,wars,rec_naval_units"]
            war_lines = ["turn,a,a_civ,b,b_civ,a_aggressor,b_aggressor"]

            with open(traj_path, "wb") as fp:
                for pid, (cid, z_dom, cities, coastal, naval, wars, wonders, techs) in enumerate(civ_specs):
                    # Construct 10D L1-normalized personality z
                    z = np.full(D_Z, 0.04, dtype=np.float32)
                    z[z_dom] = 0.64 + float(rng.uniform(-0.08, 0.08))
                    if cid == 43:
                        z[5] = 0.22  # wonder_culture
                    z = np.maximum(z, 0.01)
                    z /= z.sum()

                    # Write 21 decisions per player across Early (T20), Mid (T90), Late (T160) & all 7 hooks
                    for phase_i, turn in enumerate((25, 95, 165)):
                        # Distinct h_plan mode per (phase, civ style)
                        m = np.zeros(D_M, dtype=np.float32)
                        m[phase_i * 4 : phase_i * 4 + 4] = 1.5 + rng.normal(0.0, 0.1, size=4)
                        if wars >= 2.0:
                            m[12:16] = 2.0

                        s = np.zeros(D_S, dtype=np.float32)
                        s[0] = turn / 200.0 - 0.5
                        s[2] = math.log1p(cities) / 3.0
                        s[3] = math.log1p(cities * 9.0) / 5.0
                        s[14] = techs / 40.0 - 0.5
                        s[16] = wars / 3.0
                        s[22] = coastal
                        s[24] = wonders / 8.0
                        s[27] = naval

                        for h in range(NUM_HOOKS):
                            k = 4
                            base = np.array([100.0, 60.0, 40.0, 20.0], dtype=np.float32)
                            cands = np.zeros((k, D_C), dtype=np.float32)
                            if h == 0:
                                cands[0, 0] = 1.0  # Economy/Growth Bldg (r3 default)
                                cands[1, 0] = 1.0
                                cands[1, 7] = 1.0  # World Wonder
                                cands[2, 1] = 1.0
                                cands[2, 9] = 1.0  # Naval Unit
                                cands[3, 1] = 1.0
                                cands[3, 10] = 1.0  # Melee/Combat Unit
                            elif h == 6:
                                cands[0, 0] = 1.0  # Hedgehog (defensive)
                                cands[1, 5] = 1.0  # Steamroll (offensive)
                                cands[2, 6] = 1.0  # Surgical City Strike (offensive)
                                cands[3, 3] = 1.0  # Withdraw
                                if naval > 0.4:
                                    cands[:, 7] = 1.0
                            else:
                                for ci in range(k):
                                    cands[ci, ci % 6] = 1.0

                            # Override r3 default (0) deterministically based on override_bias & civ
                            if float(rng.random()) < override_bias:
                                if h == 0 and cid in (43, 25):
                                    chosen = 1  # World Wonder
                                elif h == 0 and cid == 5:
                                    chosen = 2  # Naval Unit
                                elif h == 6 and cid == 44:
                                    chosen = 1  # Steamroll
                                else:
                                    chosen = 2
                                logp = math.log(0.88)
                            else:
                                chosen = 0
                                logp = math.log(0.75)

                            write_cvtraj_v2_record(
                                fp=fp,
                                turn=turn,
                                player_id=pid,
                                civ_id=cid,
                                hook_id=h,
                                chosen_idx=chosen,
                                temp=0.7,
                                log_prob=logp,
                                z=z,
                                m=m,
                                s=s,
                                base_scores=base,
                                cands=cands,
                            )

                    sum_lines.append(
                        f"180,{pid},Civ{cid},1,{cities + rng.uniform(-0.2, 0.2):.1f},{cities * 10:.0f},10,600,{techs + rng.uniform(-1, 1):.1f},8,400,20,90,30,250,{wonders:.1f},{wars:.1f},{naval * 10:.1f}"
                    )
                    if wars >= 2.0:
                        war_lines.append(f"100,{pid},Zulu,{(pid + 1) % 4},Other,1,0")
                        war_lines.append(f"120,{pid},Zulu,{(pid + 2) % 4},Other,1,0")

            (gdir / "summary.csv").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
            (gdir / "wars.csv").write_text("\n".join(war_lines) + "\n", encoding="utf-8")

    def test_interpret_end_to_end_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            iter0_dir = troot / "iter0"
            final_dir = troot / "final"
            out_dir = troot / "report"
            self._generate_synthetic_traj_dir(iter0_dir, override_bias=0.15)
            self._generate_synthetic_traj_dir(final_dir, override_bias=0.75)

            rep = analyze_directory(final_dir, n_clusters=4, top_excerpts=10)
            self.assertEqual(rep["n_games"], 4)
            self.assertEqual(rep["n_records"], 4 * 4 * 3 * NUM_HOOKS)
            self.assertGreater(rep["hook_analysis"]["overall_override_rate"], 0.5)
            self.assertEqual(len(rep["hook_analysis"]["hooks"]), NUM_HOOKS)

            # Personality trait lift: aggression -> wars, naval -> naval_share, science -> techs
            traits = rep["personality_lift"]["traits"]
            self.assertEqual(len(traits), D_Z)
            self.assertGreater(traits["aggression"]["metrics"]["wars"]["r"], 0.5)
            self.assertGreater(traits["naval"]["metrics"]["naval_share"]["r"], 0.5)
            self.assertGreater(traits["science"]["metrics"]["techs"]["r"], 0.5)

            # Iconic civ diffs: Venice vs Zulu vs England vs Korea
            civ_by_name = {c["civ_name"]: c for c in rep["civ_diffs"]["civs"]}
            self.assertIn("Venice", civ_by_name)
            self.assertIn("Zulu", civ_by_name)
            self.assertIn("England", civ_by_name)
            self.assertIn("Korea", civ_by_name)
            self.assertLess(civ_by_name["Venice"]["mean_cities"], civ_by_name["Zulu"]["mean_cities"])
            self.assertGreater(civ_by_name["England"]["naval_unit_share"], civ_by_name["Zulu"]["naval_unit_share"])
            self.assertGreater(civ_by_name["Korea"]["mean_techs"], civ_by_name["Zulu"]["mean_techs"])

            # Plan memory clustering
            pm = rep["plan_memory"]
            self.assertEqual(len(pm["modes"]), 4)
            self.assertGreater(sum(pm["pca_explained_variance"]), 0.5)

            # Excerpts
            self.assertEqual(len(rep["excerpts"]), 10)
            self.assertIn("Overrode r3 default", rep["excerpts"][0]["text"])

            # Full CLI with --compare iter0 vs final
            rc = interpret_main(
                [
                    "--traj-dir", str(final_dir),
                    "--compare", f"iter0={iter0_dir}",
                    "--compare", f"final={final_dir}",
                    "--out", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "interpret_report.json").exists())
            self.assertTrue((out_dir / "interpret_report.md").exists())
            md = (out_dir / "interpret_report.md").read_text(encoding="utf-8")
            self.assertIn("Checkpoint Progression Comparison", md)
            self.assertIn("10D Personality Trait Lift", md)
            self.assertIn("Iconic Civ Behavioral Diffs", md)
            self.assertIn("Plan Memory", md)
            self.assertIn("Top High-Confidence NN Override Excerpts", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
