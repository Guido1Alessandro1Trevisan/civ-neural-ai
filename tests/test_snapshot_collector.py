#!/usr/bin/env python3
"""Unit tests for Wave 11 snapshot-bank collector (`scripts/collect_hard_snapshots.py`)
and `cpp/patches/w11_city_focus_hook.diff` structural integrity.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

COLLECTOR_PATH = REPO_ROOT / "scripts" / "collect_hard_snapshots.py"
PATCH_PATH = REPO_ROOT / "cpp" / "patches" / "w11_city_focus_hook.diff"
DLL_WORK_DIR = REPO_ROOT / "build" / "work" / "Community-Patch-DLL-v3"


def _load_collector_module():
    spec = importlib.util.spec_from_file_location("collect_hard_snapshots", str(COLLECTOR_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


SUMMARY_COLS = [
    "turn", "player", "alive", "cities", "population", "production", "score",
    "techs", "policies", "gold", "gold_per_turn", "happiness", "science",
    "land", "military_might", "wonders", "wars", "era",
]
WARS_COLS = ["turn", "a", "b", "a_warscore", "b_warscore"]


def _make_summary_row(
    turn: int,
    player: int,
    *,
    alive: int = 1,
    cities: int = 4,
    military_might: int = 500,
    score: int = 400,
    techs: int = 18,
    wars: int = 0,
    era: int = 2,
) -> Dict[str, object]:
    return {
        "turn": turn,
        "player": player,
        "alive": alive,
        "cities": cities,
        "population": cities * 6,
        "production": cities * 15,
        "score": score,
        "techs": techs,
        "policies": 6,
        "gold": 250,
        "gold_per_turn": 20,
        "happiness": 8,
        "science": 60,
        "land": cities * 12,
        "military_might": military_might,
        "wonders": 1,
        "wars": wars,
        "era": era,
    }


class TestSnapshotCollector(unittest.TestCase):
    def test_parsers_and_defaults(self) -> None:
        mod = _load_collector_module()

        self.assertEqual(mod.DEFAULT_TURNS, (60, 100, 140, 180, 220, 280))
        self.assertEqual(
            mod.DEFAULT_HANDICAPS,
            ("PRINCE:100", "KING:100", "EMPEROR:100", "IMMORTAL:100", "DEITY:100"),
        )

        h_king = mod.parse_handicap_spec("KING:100")
        self.assertEqual(h_king.handicap, "HANDICAP_KING")
        self.assertEqual(h_king.pct, 100)
        self.assertEqual(h_king.slug, "king100")
        self.assertFalse(h_king.is_fair)

        h_prince = mod.parse_handicap_spec("PRINCE:100")
        self.assertEqual(h_prince.handicap, "HANDICAP_PRINCE")
        self.assertTrue(h_prince.is_fair)

        h_deity = mod.parse_handicap_spec("handicap_deity:75")
        self.assertEqual(h_deity.handicap, "HANDICAP_DEITY")
        self.assertEqual(h_deity.pct, 75)
        self.assertEqual(h_deity.slug, "deity75")

        self.assertEqual(
            mod.parse_turns("T280,60,180,100,220,140,100"),
            [60, 100, 140, 180, 220, 280],
        )
        self.assertEqual(
            mod.parse_maps("pangaea,Continents.lua,archipelago"),
            ["Pangaea.lua", "Continents.lua", "Archipelago.lua"],
        )

    def test_classify_all_game_state_buckets(self) -> None:
        mod = _load_collector_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            snap = tmp_path / "dummy.civ5snap"
            snap.write_bytes(b"CIV5SNAP" * 256)

            # 1. prewar at T100
            s_pre = tmp_path / "prewar_summary.csv"
            w_pre = tmp_path / "prewar_wars.csv"
            _write_csv(s_pre, SUMMARY_COLS, [
                _make_summary_row(100, 0, cities=4, military_might=400, techs=16, era=2),
                _make_summary_row(100, 1, cities=5, military_might=480, techs=17, era=2),
            ])
            _write_csv(w_pre, WARS_COLS, [])
            rec = mod.classify_snapshot_state(s_pre, w_pre, snap, "r_pre", 100, "Pangaea.lua", 1)
            self.assertEqual(rec.bucket, "prewar")
            self.assertEqual(rec.active_wars, 0)
            self.assertEqual(rec.nn_cities, 4)

            # 2. active_war at T140 (parity military & positive/neutral warscore)
            s_war = tmp_path / "war_summary.csv"
            w_war = tmp_path / "war_wars.csv"
            _write_csv(s_war, SUMMARY_COLS, [
                _make_summary_row(140, 0, cities=5, military_might=900, techs=26, era=3),
                _make_summary_row(140, 1, cities=5, military_might=950, techs=26, era=3),
            ])
            _write_csv(w_war, WARS_COLS, [
                {"turn": 140, "a": 0, "b": 1, "a_warscore": 12.5, "b_warscore": -12.5},
            ])
            rec = mod.classify_snapshot_state(s_war, w_war, snap, "r_war", 140, "Continents.lua", 2)
            self.assertEqual(rec.bucket, "active_war")
            self.assertEqual(rec.active_wars, 1)

            # 3a. crisis via outnumbered military at war
            s_cr1 = tmp_path / "crisis1_summary.csv"
            w_cr1 = tmp_path / "crisis1_wars.csv"
            _write_csv(s_cr1, SUMMARY_COLS, [
                _make_summary_row(140, 0, cities=4, military_might=400, techs=24, era=3),
                _make_summary_row(140, 1, cities=7, military_might=900, techs=28, era=3),
            ])
            _write_csv(w_cr1, WARS_COLS, [
                {"turn": 140, "a": 1, "b": 0, "a_warscore": 15.0, "b_warscore": -15.0},
            ])
            rec = mod.classify_snapshot_state(s_cr1, w_cr1, snap, "r_cr1", 140, "Pangaea.lua", 3)
            self.assertEqual(rec.bucket, "crisis")

            # 3b. crisis via negative warscore <= -25 in wars.csv
            s_cr2 = tmp_path / "crisis2_summary.csv"
            w_cr2 = tmp_path / "crisis2_wars.csv"
            _write_csv(s_cr2, SUMMARY_COLS, [
                _make_summary_row(180, 0, cities=5, military_might=1000, techs=34, era=4),
                _make_summary_row(180, 1, cities=5, military_might=1050, techs=35, era=4),
            ])
            _write_csv(w_cr2, WARS_COLS, [
                {"turn": 180, "a": 0, "b": 1, "a_warscore": -35.0, "b_warscore": 35.0},
            ])
            rec = mod.classify_snapshot_state(s_cr2, w_cr2, snap, "r_cr2", 180, "Pangaea.lua", 4)
            self.assertEqual(rec.bucket, "crisis")
            self.assertAlmostEqual(rec.min_warscore, -35.0)

            # 3c. crisis via recent city loss detected purely from summary.csv history
            s_cr3 = tmp_path / "crisis3_summary.csv"
            _write_csv(s_cr3, SUMMARY_COLS, [
                _make_summary_row(172, 0, cities=6, military_might=800),
                _make_summary_row(180, 0, cities=5, military_might=850),
                _make_summary_row(180, 1, cities=6, military_might=800),
            ])
            rec = mod.classify_snapshot_state(s_cr3, None, snap, "r_cr3", 180, "Pangaea.lua", 5)
            self.assertEqual(rec.bucket, "crisis")
            self.assertTrue(rec.recent_city_loss)

            # 4a. endgame at T220 at peace
            s_end1 = tmp_path / "end1_summary.csv"
            _write_csv(s_end1, SUMMARY_COLS, [
                _make_summary_row(220, 0, cities=8, military_might=2200, techs=48, era=5),
                _make_summary_row(220, 1, cities=9, military_might=2400, techs=50, era=5),
            ])
            rec = mod.classify_snapshot_state(s_end1, None, snap, "r_end1", 220, "Archipelago.lua", 6)
            self.assertEqual(rec.bucket, "endgame")

            # 4b. endgame at T280 even with parity active war
            s_end2 = tmp_path / "end2_summary.csv"
            w_end2 = tmp_path / "end2_wars.csv"
            _write_csv(s_end2, SUMMARY_COLS, [
                _make_summary_row(280, 0, cities=9, military_might=3500, techs=62, era=6),
                _make_summary_row(280, 1, cities=9, military_might=3600, techs=64, era=6),
            ])
            _write_csv(w_end2, WARS_COLS, [
                {"turn": 280, "a": 0, "b": 1, "a_warscore": 5.0, "b_warscore": -5.0},
            ])
            rec = mod.classify_snapshot_state(s_end2, w_end2, snap, "r_end2", 280, "Pangaea.lua", 7)
            self.assertEqual(rec.bucket, "endgame")

            # 5. eliminated
            s_dead = tmp_path / "dead_summary.csv"
            _write_csv(s_dead, SUMMARY_COLS, [
                _make_summary_row(100, 0, alive=0, cities=0, military_might=0),
                _make_summary_row(100, 1, alive=1, cities=7, military_might=800),
            ])
            rec = mod.classify_snapshot_state(s_dead, None, snap, "r_dead", 100, "Pangaea.lua", 8)
            self.assertEqual(rec.bucket, "eliminated")

    def test_true_victory_rollout_tags_t160_to_t240(self) -> None:
        mod = _load_collector_module()

        for t in (60, 100, 140, 159, 241, 280):
            pol = mod.rollout_policy_for_turn(t)
            self.assertFalse(pol["true_victory_rollout"])

        for t in (160, 180, 200, 220, 240):
            pol = mod.rollout_policy_for_turn(t)
            self.assertEqual(
                pol,
                {
                    "true_victory_rollout": True,
                    "horizon_turns": 260,
                    "max_turns": 450,
                },
            )

    def test_parallel_collector_end_to_end_and_learner_manifest_compat(self) -> None:
        """Run collect_hard_snapshots.py with a fake parallel civ5-headless binary and verify
        the emitted save_pool_manifest.json loads cleanly via CoEvLearnerServer._load_save_pool_manifest.
        """
        mod = _load_collector_module()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "fake_civ5_headless.py"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import csv, os, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "def get(flag, default=''):\n"
                "    return args[args.index(flag) + 1] if flag in args else default\n"
                "save_turn = int(get('--save-turn', '60'))\n"
                "save_out = Path(get('--save-out'))\n"
                "summary_p = Path(get('--summary'))\n"
                "wars_p = Path(get('--wars'))\n"
                "seed = int(get('--seed', '1'))\n"
                "opp_h = os.environ.get('CIV5_NN_OPPONENT_HANDICAP', 'HANDICAP_PRINCE')\n"
                "save_out.parent.mkdir(parents=True, exist_ok=True)\n"
                "save_out.write_bytes((f'CIV5SNAP:{opp_h}:{seed}:{save_turn}:' * 80).encode())\n"
                "cols = ['turn','player','alive','cities','population','production','score','techs',\n"
                "        'policies','gold','gold_per_turn','happiness','science','land','military_might','wonders','wars','era']\n"
                "dead = (opp_h == 'HANDICAP_DEITY' and seed == 9999 and save_turn >= 180)\n"
                "in_war = (save_turn in (100, 140, 180) and opp_h != 'HANDICAP_PRINCE')\n"
                "crisis = (opp_h == 'HANDICAP_IMMORTAL' and save_turn == 140)\n"
                "with summary_p.open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=cols)\n"
                "    w.writeheader()\n"
                "    w.writerow({\n"
                "        'turn': save_turn, 'player': 0, 'alive': 0 if dead else 1,\n"
                "        'cities': 0 if dead else 5, 'population': 30, 'production': 70,\n"
                "        'score': 500 + save_turn, 'techs': max(8, save_turn // 5), 'policies': 8,\n"
                "        'gold': 300, 'gold_per_turn': 25, 'happiness': 6, 'science': 90,\n"
                "        'land': 50, 'military_might': 300 if crisis else 900, 'wonders': 1,\n"
                "        'wars': 1 if in_war else 0, 'era': min(7, save_turn // 40),\n"
                "    })\n"
                "    w.writerow({\n"
                "        'turn': save_turn, 'player': 1, 'alive': 1,\n"
                "        'cities': 6, 'population': 36, 'production': 85,\n"
                "        'score': 550 + save_turn, 'techs': max(9, save_turn // 5), 'policies': 9,\n"
                "        'gold': 400, 'gold_per_turn': 30, 'happiness': 10, 'science': 100,\n"
                "        'land': 60, 'military_might': 1000, 'wonders': 2,\n"
                "        'wars': 1 if in_war else 0, 'era': min(7, save_turn // 40),\n"
                "    })\n"
                "with wars_p.open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['turn','a','b','a_warscore','b_warscore'])\n"
                "    w.writeheader()\n"
                "    if in_war and not dead:\n"
                "        ws = -40.0 if crisis else 5.0\n"
                "        w.writerow({'turn': save_turn, 'a': 0, 'b': 1, 'a_warscore': ws, 'b_warscore': -ws})\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            out_dir = tmp_path / "snap_bank"
            rc = mod.main([
                "--binary", str(fake_bin),
                "--db", "data/equal.db",
                "--out-dir", str(out_dir),
                "--turns", "60,100,140,180,220,280",
                "--handicaps", "PRINCE:100,KING:100,EMPEROR:100,IMMORTAL:100,DEITY:100",
                "--maps", "Pangaea.lua",
                "--seeds", "1001,9999",
                "--workers", "4",
                "--min-snap-bytes", "64",
            ])
            self.assertEqual(rc, 0)

            manifest_path = out_dir / "save_pool_manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            # 5 handicaps * 1 map * 2 seeds * 6 turns = 60 jobs; 3 eliminated (DEITY seed=9999 at T180, T220, T280)
            self.assertEqual(manifest["counts"]["total_jobs"], 60)
            self.assertEqual(manifest["counts"]["eliminated"], 3)
            self.assertEqual(manifest["counts"]["valid_roots"], 57)
            self.assertEqual(manifest["counts"]["failed"], 0)
            self.assertEqual(len(manifest["roots"]), 57)

            by_bucket = manifest["counts"]["by_bucket"]
            for b in ("prewar", "active_war", "crisis", "endgame"):
                self.assertGreater(by_bucket[b], 0, f"Expected non-zero count for bucket {b}, got {by_bucket}")

            for root in manifest["roots"]:
                t = root["save_turn"]
                self.assertEqual(root["turn"], t)
                if 160 <= t <= 240:
                    self.assertTrue(root["true_victory_rollout"])
                    self.assertEqual(root["horizon_turns"], 260)
                    self.assertEqual(root["max_turns"], 450)
                else:
                    self.assertFalse(root["true_victory_rollout"])

            # Verify --resume skips re-running cleanly
            rc_resume = mod.main([
                "--binary", str(fake_bin),
                "--db", "data/equal.db",
                "--out-dir", str(out_dir),
                "--turns", "60,100,140,180,220,280",
                "--handicaps", "PRINCE:100,KING:100,EMPEROR:100,IMMORTAL:100,DEITY:100",
                "--maps", "Pangaea.lua",
                "--seeds", "1001,9999",
                "--workers", "4",
                "--min-snap-bytes", "64",
                "--resume",
            ])
            self.assertEqual(rc_resume, 0)

            # Direct schema compatibility check with CoEvLearnerServer._load_save_pool_manifest
            from civ_ai.civ5.training.coev_learner_server import (
                CoEvLearnerServer,
                build_parser as build_coev_parser,
            )

            srv_args = build_coev_parser().parse_args([
                "--port", "0",
                "--work-dir", str(tmp_path / "coev_work"),
                "--arch", "v3",
                "--device", "cpu",
                "--no-resume",
                "--no-enable-all5",
                "--save-fork-prob", "0.5",
                "--save-pool-manifest", str(manifest_path),
            ])
            srv = CoEvLearnerServer(srv_args)
            self.assertEqual(len(srv._save_pool), 57)
            self.assertEqual(len(srv._save_pool_by_id), 57)

            sample_entry = srv._save_pool[0]
            self.assertTrue(bool(sample_entry["sha256"]))
            snap_bytes = srv.get_save_snap_bytes(sample_entry["root_id"])
            self.assertIsNotNone(snap_bytes)
            assert snap_bytes is not None
            self.assertGreaterEqual(len(snap_bytes[0]), 64)

            # Also verify _build_fork_group_specs_locked honors true_victory_rollout / horizon_turns / max_turns
            tv_entries = [e for e in srv._save_pool if e.get("true_victory_rollout") is True]
            self.assertEqual(len(tv_entries), 18)
            tv_entry = next(e for e in tv_entries if e["save_turn"] == 220)
            self.assertEqual(tv_entry["horizon_turns"], 260)
            self.assertEqual(tv_entry["max_turns"], 450)
            specs = srv._build_fork_group_specs_locked(tv_entry)
            self.assertGreaterEqual(len(specs), 2)
            self.assertEqual(specs[0]["root_id"], tv_entry["root_id"])
            self.assertTrue(specs[0]["reseed"])
            self.assertEqual(specs[0]["turns"], 450)

    def test_chained_turn_planning(self) -> None:
        mod = _load_collector_module()
        chains = mod.plan_snapshot_jobs(
            out_dir=Path("/tmp/snap_test"),
            handicaps=mod.parse_handicaps("PRINCE:100,KING:100"),
            maps=["Pangaea.lua"],
            turns=[60, 100, 140, 180, 220, 280],
            seeds=[101],
            chain_turns=True,
        )
        self.assertEqual(len(chains), 2)
        for ch in chains:
            self.assertEqual([j.save_turn for j in ch], [60, 100, 140, 180, 220, 280])
            self.assertIsNone(ch[0].load_save)
            for prev_j, cur_j in zip(ch, ch[1:]):
                self.assertEqual(cur_j.load_save, prev_j.snapshot_path)

    def test_w11_city_focus_hook_diff_integrity(self) -> None:
        self.assertTrue(PATCH_PATH.exists(), f"Missing patch: {PATCH_PATH}")
        text = PATCH_PATH.read_text(encoding="utf-8")

        diff_headers = [line for line in text.splitlines() if line.startswith("diff --git ")]
        self.assertEqual(
            diff_headers,
            ["diff --git a/CvGameCoreDLL_Expansion2/CvCityCitizens.cpp b/CvGameCoreDLL_Expansion2/CvCityCitizens.cpp"],
        )

        self.assertIn("#ifdef CIV5_NN_CITY_FOCUS_HOOK", text)
        self.assertIn("CIV5_NN_CITY_FOCUS_ENABLE", text)
        self.assertIn("W11_HOOK_CITY_FOCUS = 7", text)

        for focus_enum in (
            "NO_CITY_AI_FOCUS_TYPE",
            "CITY_AI_FOCUS_TYPE_FOOD",
            "CITY_AI_FOCUS_TYPE_PRODUCTION",
            "CITY_AI_FOCUS_TYPE_GOLD",
            "CITY_AI_FOCUS_TYPE_SCIENCE",
            "CITY_AI_FOCUS_TYPE_CULTURE",
            "CITY_AI_FOCUS_TYPE_GREAT_PEOPLE",
            "CITY_AI_FOCUS_TYPE_FAITH",
        ):
            self.assertIn(focus_enum, text)

        self.assertIn("IsPuppet()", text)
        self.assertIn("IsResistance()", text)
        self.assertIn("getPopulation() > 1", text)
        self.assertIn("IsForcedAvoidGrowth()", text)
        self.assertIn("bStarving", text)
        self.assertIn("% 4u", text)

        if DLL_WORK_DIR.exists():
            res = subprocess.run(
                ["patch", "-p1", "-l", "--batch", "--forward", "--fuzz=0", "--dry-run"],
                cwd=str(DLL_WORK_DIR),
                input=text,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Dry-run patch failed: {res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
