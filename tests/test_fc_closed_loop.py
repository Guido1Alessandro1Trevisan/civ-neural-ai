#!/usr/bin/env python3
"""Fast unit tests for the unified Closed-Loop Telemetry -> Save-Bank -> Eval -> Promotion Gate stack."""
from __future__ import annotations

import csv
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_save_bank as sb  # noqa: E402
import fc_eval  # noqa: E402
import inspect_rl_telemetry as tel  # noqa: E402
import run_fc_rl_production as prod  # noqa: E402
from civ_ai.civ5.eval import stats_ci  # noqa: E402


def _write_synthetic_summary_csv(path: Path) -> None:
    """Create a realistic 6-player summary.csv spanning T50..T260 with bankruptcy & unhappiness."""
    cols = [
        "turn", "player", "alive", "cities", "population", "science", "production",
        "gold", "gold_per_turn", "happiness", "techs", "workers", "wonders",
        "military_might", "military_units", "score", "won",
    ]
    rows: List[Dict[str, Any]] = []
    # Build turns 50, 100, 150, 200, 210..215, 260
    turns = [50, 100, 150, 200, 210, 211, 212, 260]
    for t in turns:
        for pid in range(6):
            if pid == 0:
                cities = 2 if t == 50 else (4 if t == 100 else (5 if t == 150 else 6))
                workers = 1 if t == 50 else (3 if t == 100 else 5)
                sci = 12 if t == 50 else (45 if t == 100 else (110 if t == 150 else (210 if t == 200 else 320)))
                # Bankrupt on T210, T211, T212 (3 turns), unhappy on T150 & T210 (2 turns)
                if t in (210, 211, 212):
                    gold, gpt = 0, -14.0 if t == 211 else -8.0
                else:
                    gold, gpt = 250, 18.0
                hap = -3 if t in (150, 210) else 8
                techs = 8 if t == 50 else (20 if t == 100 else (35 if t == 150 else (52 if t == 200 else 68)))
                score = t * 5
                won = 1 if t == 260 else 0
            else:
                cities = 3
                workers = 2
                sci = max(10, t // 2)
                gold, gpt, hap = 100, 5.0, 4
                techs = max(5, t // 5)
                score = t * 3
                won = 0
            rows.append({
                "turn": t, "player": pid, "alive": 1, "cities": cities,
                "population": cities * 6, "science": sci, "production": cities * 10,
                "gold": gold, "gold_per_turn": gpt, "happiness": hap, "techs": techs,
                "workers": workers, "wonders": 1 if pid == 0 and t >= 150 else 0,
                "military_might": cities * 100, "military_units": cities * 2,
                "score": score, "won": won,
            })
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _write_synthetic_fct1(path: Path) -> None:
    """Write a minimal valid `.fct1` v2 FP32 binary stream with Rocketry, Apollo, SS parts & GP_SPACESHIP."""
    dw, dc = 32, 16
    buf = bytearray()
    # Header: magic, ver, dw, dc, fdtype=0 (fp32), flags=0
    buf.extend(struct.pack("<6I", 0x31544346, 2, dw, dc, 0, 0))

    def add_decision(turn: int, seat: int, sub_id: int, verbs: List[int], feats: List[List[float]], chosen: int) -> None:
        k = len(verbs)
        buf.extend(struct.pack("<I", 2))  # FTYPE = decision
        buf.extend(struct.pack("<2i4BI4h2f", turn, seat, sub_id, 0, 0, k, 0, 0, 0, chosen, 0, -0.5, 0.2))
        buf.extend(struct.pack("<16f", *([0.0] * 16)))  # act_feat
        buf.extend(bytes(verbs))
        buf.extend(bytes([0] * k))  # ptr
        buf.extend(struct.pack(f"<{k * 2}h", *([0] * (k * 2))))  # rel_qr
        for row in feats:
            buf.extend(struct.pack(f"<{dc}f", *row))

    def _f(f0: float = 0.0, f2: float = 0.0, f12: float = 0.0) -> List[float]:
        arr = [0.0] * dc
        arr[0] = f0
        arr[2] = f2
        arr[12] = f12
        return arr

    # T230: Apollo offered (verb=6, f12=1.0), not picked
    add_decision(230, 0, 1, [5, 6], [_f(), _f(f12=1.0)], chosen=0)
    # T231: Apollo offered & picked
    add_decision(231, 0, 1, [5, 6], [_f(), _f(f12=1.0)], chosen=1)
    # T255: SS part offered (verb=4, f12=1.0) & picked -> exact apollo_done_turn = 255
    add_decision(255, 0, 1, [4, 5], [_f(f12=1.0), _f()], chosen=0)
    # T260: SS part offered & NOT picked
    add_decision(260, 0, 1, [4, 5], [_f(f12=1.0), _f()], chosen=1)
    # T270, T275, T280: 3x GP_SPACESHIP additions (sub_id=14, f12>0.75, f0>=3.5, f2>=2.5)
    for t_add in (270, 275, 280):
        add_decision(t_add, 0, 14, [60], [_f(f0=4.0, f2=3.0, f12=1.0)], chosen=0)

    path.write_bytes(bytes(buf))


class TestTelemetryExtraction(unittest.TestCase):
    def test_parse_summary_csv_snapshots_bankruptcy_and_vts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "summary.csv"
            _write_synthetic_summary_csv(p)

            ev = fc_eval.parse_summary_csv(p, seat=0)
            self.assertTrue(ev["summary_valid"])
            self.assertEqual(ev["end_turn"], 260)
            self.assertEqual(ev["snapshots"]["t50"]["cities"], 2)
            self.assertEqual(ev["snapshots"]["t100"]["cities"], 4)
            self.assertEqual(ev["snapshots"]["t100"]["workers"], 3)
            self.assertEqual(ev["snapshots"]["t150"]["happiness"], -3)
            self.assertEqual(ev["snapshots"]["t200"]["sci"], 210)
            self.assertEqual(ev["snapshots"]["terminal"]["techs"], 68)
            self.assertEqual(ev["bankrupt_turns"], 3)
            self.assertEqual(ev["first_bankrupt_turn"], 210)
            self.assertAlmostEqual(ev["min_gpt"], -14.0, places=2)
            self.assertEqual(ev["unhappy_turns"], 2)
            self.assertEqual(ev["zero_wonder_vts_rank"], 1)
            self.assertEqual(ev["score_rank"], 1)

            pr = prod.parse_summary_csv_stats(p, seat=0)
            self.assertTrue(pr["summary_valid"])
            self.assertEqual(pr["t100_cities"], 4)
            self.assertEqual(pr["t100_workers"], 3)
            self.assertEqual(pr["t200_sci"], 210)
            self.assertEqual(pr["bankrupt_turns"], 3)
            self.assertEqual(pr["first_bankrupt_turn"], 210)
            self.assertAlmostEqual(pr["min_gpt"], -14.0, places=2)
            self.assertEqual(pr["unhappy_turns"], 2)
            self.assertEqual(pr["seat0_rank"], 1)
            self.assertTrue(pr["won"])

    def test_space_funnel_extraction_compact_and_fct1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fct1_p = Path(td) / "g.fct1"
            _write_synthetic_fct1(fct1_p)
            f_res = fc_eval.parse_fct1_space_funnel(fct1_p, seat=0)
            self.assertEqual(f_res["rocketry_turn"], 230)
            self.assertEqual(f_res["apollo_offered"], 2)
            self.assertEqual(f_res["apollo_picked"], 1)
            self.assertEqual(f_res["apollo_done_turn"], 255)
            self.assertEqual(f_res["ss_parts_offered"], 2)
            self.assertEqual(f_res["ss_parts_picked"], 1)
            self.assertEqual(f_res["ss_parts_added"], 3)

        # Verify identical extraction from compact trajectory numpy arrays in production learner
        n, k, dc = 6, 2, 16
        cand_feat = np.zeros((n, k, dc), dtype=np.float32)
        cand_verb = np.zeros((n, k), dtype=np.int64)
        cand_mask = np.ones((n, k), dtype=bool)
        # row 0: T230 Apollo offered not picked
        cand_verb[0] = [5, 6]
        cand_feat[0, 1, 12] = 1.0
        # row 1: T231 Apollo offered & picked
        cand_verb[1] = [5, 6]
        cand_feat[1, 1, 12] = 1.0
        # row 2: T255 SS offered & picked
        cand_verb[2] = [4, 5]
        cand_feat[2, 0, 12] = 1.0
        # row 3: T260 SS offered not picked
        cand_verb[3] = [4, 5]
        cand_feat[3, 0, 12] = 1.0
        # row 4, 5: GP_SPACESHIP additions
        for idx in (4, 5):
            cand_verb[idx] = [60, 0]
            cand_mask[idx, 1] = False
            cand_feat[idx, 0, 0] = 4.0
            cand_feat[idx, 0, 2] = 3.0
            cand_feat[idx, 0, 12] = 1.0

        compact = {
            "seats": np.zeros(n, dtype=np.int64),
            "sub_id": np.array([1, 1, 1, 1, 14, 14], dtype=np.int64),
            "turns": np.array([230, 231, 255, 260, 270, 275], dtype=np.int64),
            "cand_verb": cand_verb,
            "cand_feat": cand_feat,
            "cand_mask": cand_mask,
            "action_idx": np.array([0, 1, 0, 1, 0, 0], dtype=np.int64),
        }
        c_res = prod.extract_space_funnel_from_compact(compact, seat=0)
        self.assertEqual(c_res["rocketry_turn"], 230)
        self.assertEqual(c_res["apollo_offered"], 2)
        self.assertEqual(c_res["apollo_picked"], 1)
        self.assertTrue(c_res["apollo_done"])
        self.assertEqual(c_res["apollo_done_turn"], 255)
        self.assertEqual(c_res["ss_parts_offered"], 2)
        self.assertEqual(c_res["ss_parts_picked"], 1)
        self.assertEqual(c_res["ss_parts_added"], 2)

    def test_audit_json_nested_totals_and_stdout_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "audit.json"
            ap.write_text(json.dumps({
                "seat": 0,
                "neural_ownership_pct": 99.95,
                "totals": {"orders_cp_leak": 2, "unhandled_events": 1},
            }))
            a = fc_eval.parse_audit_json(ap, seat=0)
            self.assertEqual(a["cp_leak"], 2)
            self.assertEqual(a["unhandled"], 1)
            self.assertAlmostEqual(a["neural_ownership_pct"], 99.95, places=2)

            b = fc_eval.parse_audit_json(
                Path(td) / "missing.json",
                stdout_text="[FC-OWNERSHIP-SUMMARY] seat=0 final_turn=300 neural_ownership_pct=100.0000% neural=900 cp_leak=0 rejected=0 offered=900 unhandled=0",
                seat=0,
            )
            self.assertEqual(b["cp_leak"], 0)
            self.assertEqual(b["unhandled"], 0)
            self.assertAlmostEqual(b["neural_ownership_pct"], 100.0, places=3)


class TestFailureModeClustering(unittest.TestCase):
    def test_all_eight_loss_causes_deterministic(self) -> None:
        cases = [
            ("win", {"official_win": True, "victory_type": "SPACE", "end_turn": 270}),
            ("early_cap_fall", {
                "official_win": False, "end_turn": 112, "cap_lost": True,
                "snapshots": {"t150": {"alive": False}, "terminal": {"alive": False, "cities": 0}},
            }),
            ("military_collapse", {
                "official_win": False, "end_turn": 215, "cap_lost": True,
                "snapshots": {"t150": {"alive": True}, "terminal": {"alive": False, "cities": 0}},
            }),
            ("economy_bankruptcy", {
                "official_win": False, "end_turn": 330, "bankrupt_turns": 48, "min_gpt": -24.0,
                "snapshots": {"t150": {"alive": True}, "t200": {"sci": 180}, "terminal": {"alive": True, "cities": 5, "techs": 60}},
            }),
            ("space_stall", {
                "official_win": False, "end_turn": 330, "bankrupt_turns": 0,
                "rocketry_turn": 230, "apollo_done_turn": 250, "ss_parts_offered": 35, "ss_launched": False,
                "snapshots": {"t150": {"alive": True}, "t200": {"sci": 260}, "terminal": {"alive": True, "cities": 6, "techs": 72}},
            }),
            ("tech_lag", {
                "official_win": False, "end_turn": 330, "bankrupt_turns": 2,
                "snapshots": {"t150": {"alive": True}, "t200": {"sci": 75}, "terminal": {"alive": True, "cities": 3, "techs": 38}},
            }),
            ("rival_victory", {
                "official_win": False, "rival_win": True, "victory_type": "DIPLO", "end_turn": 285,
                "bankrupt_turns": 0,
                "snapshots": {"t150": {"alive": True}, "t200": {"sci": 190}, "terminal": {"alive": True, "cities": 5, "techs": 58}},
            }),
            ("time_loss", {
                "official_win": False, "rival_win": True, "victory_type": "TIME", "end_turn": 330,
                "bankrupt_turns": 0,
                "snapshots": {"t150": {"alive": True}, "t200": {"sci": 180}, "terminal": {"alive": True, "cities": 5, "techs": 58}},
            }),
        ]
        for expected, row in cases:
            self.assertEqual(fc_eval.classify_loss_cause(row), expected, f"Failed fc_eval case {expected}")
            # Verify production episode classifier agrees!
            snaps = row.get("snapshots") or {}
            ep = {
                "off_win": row.get("official_win", False),
                "official_end": bool(row.get("official_win") or row.get("rival_win")),
                "victory_type": row.get("victory_type", "CUTOFF"),
                "final_turn": row.get("end_turn", 0),
                "t150_alive": snaps.get("t150", {}).get("alive", True),
                "final_alive": snaps.get("terminal", {}).get("alive", True),
                "final_cities": snaps.get("terminal", {}).get("cities", 4),
                "final_techs": snaps.get("terminal", {}).get("techs", 0),
                "t200_sci": snaps.get("t200", {}).get("sci", 0),
                "bankrupt_turns": row.get("bankrupt_turns", 0),
                "min_gpt": row.get("min_gpt", 0.0),
                "rocketry_turn": row.get("rocketry_turn"),
                "apollo_done": row.get("apollo_done_turn") is not None,
                "ss_parts_offered": row.get("ss_parts_offered", 0),
                "ss_launched": row.get("ss_launched", False),
                "seat0_rank": 2,
            }
            self.assertEqual(prod.classify_episode_loss_cause(ep), expected, f"Failed prod case {expected}")

    def test_cluster_failure_modes_histogram_and_top_seeds(self) -> None:
        rows = [
            {"rc": 0, "difficulty": "deity", "seed": 1, "loss_cause": "win", "bankrupt_turns": 0, "end_turn": 280},
            {"rc": 0, "difficulty": "deity", "seed": 2, "loss_cause": "economy_bankruptcy", "bankrupt_turns": 70, "end_turn": 330},
            {"rc": 0, "difficulty": "deity", "seed": 3, "loss_cause": "economy_bankruptcy", "bankrupt_turns": 110, "end_turn": 330},
            {"rc": 0, "difficulty": "deity", "seed": 4, "loss_cause": "space_stall", "bankrupt_turns": 5, "end_turn": 330},
        ]
        cl = fc_eval.cluster_failure_modes(rows, top_k_seeds=2)
        d = cl["deity"]
        self.assertEqual(d["n_games"], 4)
        self.assertEqual(d["counts"]["win"], 1)
        self.assertEqual(d["counts"]["economy_bankruptcy"], 2)
        self.assertAlmostEqual(d["pct"]["economy_bankruptcy"], 50.0, places=1)
        # Highest bankrupt_turns seed sorted first
        self.assertEqual(d["top_failing_seeds"]["economy_bankruptcy"][0]["seed"], 3)


class TestPromotionGateAndStatsCI(unittest.TestCase):
    def test_imports_stats_ci_directly(self) -> None:
        self.assertIs(fc_eval.paired_delta_bootstrap_ci, stats_ci.paired_delta_bootstrap_ci)
        self.assertIs(fc_eval.clustered_bootstrap_ci, stats_ci.clustered_bootstrap_ci)
        self.assertIs(fc_eval.exact_mcnemar_pvalue, stats_ci.exact_mcnemar_pvalue)
        self.assertIs(fc_eval.summarize_suite_rows, stats_ci.summarize_suite_rows)

    def _make_paired_suite(
        self,
        *,
        n_prince: int = 12,
        n_emperor: int = 12,
        champ_prince_wins: int = 8,
        cand_prince_wins: int = 9,
        champ_emp_nt: int = 1,
        cand_emp_nt: int = 9,
        cand_cp_leak: int = 0,
        champ_bankr: int = 10,
        cand_bankr: int = 12,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        champ: List[Dict[str, Any]] = []
        cand: List[Dict[str, Any]] = []
        for i in range(n_prince):
            s = 720001 + i
            hw = i < champ_prince_wins
            cw = i < cand_prince_wins
            champ.append({
                "rc": 0, "difficulty": "prince", "seed": s, "seat": 0, "cp_leak": 0,
                "official_win": hw, "non_time_win": hw and (i < 3), "bankrupt_turns": champ_bankr,
            })
            cand.append({
                "rc": 0, "difficulty": "prince", "seed": s, "seat": 0,
                "cp_leak": cand_cp_leak if i == 0 else 0,
                "official_win": cw, "non_time_win": cw and (i < 8), "bankrupt_turns": cand_bankr,
            })
        for i in range(n_emperor):
            s = 720101 + i
            hnt = i < champ_emp_nt
            cnt = i < cand_emp_nt
            champ.append({
                "rc": 0, "difficulty": "emperor", "seed": s, "seat": 0, "cp_leak": 0,
                "official_win": hnt, "non_time_win": hnt, "bankrupt_turns": champ_bankr,
            })
            cand.append({
                "rc": 0, "difficulty": "emperor", "seed": s, "seat": 0, "cp_leak": 0,
                "official_win": cnt, "non_time_win": cnt, "bankrupt_turns": cand_bankr,
            })
        return cand, champ

    def test_promote_when_all_guards_pass(self) -> None:
        cand, champ = self._make_paired_suite()
        gate = fc_eval.evaluate_promotion_gate(cand, champ, n_boot=1000)
        self.assertEqual(gate["verdict"], "PROMOTE")
        self.assertTrue(gate["checks"]["cp_leak_zero"])
        self.assertTrue(gate["checks"]["paired_ci_positive"])
        self.assertTrue(gate["checks"]["fair_noninferior"])
        self.assertTrue(gate["checks"]["bankrupt_guard"])

    def test_no_promote_on_cp_leak(self) -> None:
        cand, champ = self._make_paired_suite(cand_cp_leak=1)
        gate = fc_eval.evaluate_promotion_gate(cand, champ, n_boot=1000)
        self.assertEqual(gate["verdict"], "NO-PROMOTE")
        self.assertFalse(gate["checks"]["cp_leak_zero"])

    def test_no_promote_on_nonpositive_ci(self) -> None:
        cand, champ = self._make_paired_suite(cand_emp_nt=1, champ_emp_nt=1, cand_prince_wins=8, champ_prince_wins=8)
        # Make non_time identical across prince as well
        for c, h in zip(cand, champ):
            c["non_time_win"] = h["non_time_win"]
        gate = fc_eval.evaluate_promotion_gate(cand, champ, n_boot=1000)
        self.assertEqual(gate["verdict"], "NO-PROMOTE")
        self.assertFalse(gate["checks"]["paired_ci_positive"])

    def test_no_promote_on_fair_prince_drop(self) -> None:
        cand, champ = self._make_paired_suite(champ_prince_wins=10, cand_prince_wins=6)  # -33.3pp drop!
        gate = fc_eval.evaluate_promotion_gate(cand, champ, n_boot=1000)
        self.assertEqual(gate["verdict"], "NO-PROMOTE")
        self.assertFalse(gate["checks"]["fair_noninferior"])
        self.assertLess(gate["fair_delta_pp"], -5.0)

    def test_no_promote_on_bankruptcy_spiral(self) -> None:
        cand, champ = self._make_paired_suite(champ_bankr=10, cand_bankr=32)  # +22T spiral > +15T!
        gate = fc_eval.evaluate_promotion_gate(cand, champ, n_boot=1000)
        self.assertEqual(gate["verdict"], "NO-PROMOTE")
        self.assertFalse(gate["checks"]["bankrupt_guard"])
        self.assertGreater(gate["bankrupt_delta_turns"], 15.0)

    def test_deity_certification_tag(self) -> None:
        # 26/36 Deity wins -> 95% Wilson CI lower bound = 55.9% > 50% -> DEITY_CERTIFIED
        deity_pass = [
            {"rc": 0, "difficulty": "deity", "seed": 900001 + i, "seat": 0, "cp_leak": 0,
             "official_win": i < 26, "non_time_win": i < 20, "bankrupt_turns": 5}
            for i in range(36)
        ]
        g_pass = fc_eval.evaluate_promotion_gate(deity_pass)
        self.assertTrue(g_pass["deity_certified"])
        self.assertIn("DEITY_CERTIFIED", g_pass["certification_tags"])
        self.assertGreater(g_pass["checks"]["deity_wilson_ci"][0], 0.50)

        # 18/36 Deity wins -> 95% Wilson CI lower bound = 34.5% <= 50% -> NOT certified
        deity_low = [dict(r, official_win=(i < 18)) for i, r in enumerate(deity_pass)]
        g_low = fc_eval.evaluate_promotion_gate(deity_low)
        self.assertFalse(g_low["deity_certified"])
        self.assertEqual(g_low["certification_tags"], [])

        # 30/36 with cp_leak=1 -> NOT certified!
        deity_leak = [dict(r, official_win=(i < 30), cp_leak=(1 if i == 0 else 0)) for i, r in enumerate(deity_pass)]
        g_leak = fc_eval.evaluate_promotion_gate(deity_leak)
        self.assertFalse(g_leak["deity_certified"])

    def test_gpu_transfer_gap_and_pt_to_cvfc_v1_export_and_record_result(self) -> None:
        import torch
        from civ_ai.civ5.models.pure_civformer import PureCivFormer

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tiny = PureCivFormer(d_model=32, n_heads=2, world_layers=1, action_layers=1, d_ffn_world=64, d_ffn_action=64, d_mem=16)
            pt_path = td_p / "gpu_trained_tiny.pt"
            torch.save({
                "arch": "pure_civformer",
                "arch_kwargs": {"d_model": 32, "n_heads": 2, "world_layers": 1, "action_layers": 1, "d_ffn": 64, "d_mem": 16},
                "state_dict": tiny.state_dict(),
            }, pt_path)

            cvfc_path, meta = fc_eval.ensure_cvfc_v1(pt_path, td_p / "exp")
            self.assertTrue(meta["exported_from_pt"])
            self.assertTrue(cvfc_path.is_file())
            self.assertEqual(meta["header"]["version"], 1)
            self.assertEqual(meta["header"]["d_model"], 32)

            real_rows = [
                {"rc": 0, "difficulty": "prince", "seed": 1 + i, "seat": 0, "cp_leak": 0,
                 "official_win": i < 6, "non_time_win": i < 4, "time_win": 4 <= i < 6,
                 "rival_win": i >= 6, "official_ended": True, "victory_type": "SPACE" if i < 4 else "TIME",
                 "zero_wonder_vts_rank": 1 if i < 6 else 3, "score_rank": 1 if i < 6 else 3,
                 "end_turn": 280, "t100_cities": 4, "t100_workers": 3, "t200_sci": 200,
                 "bankrupt_turns": 2, "unhappy_turns": 1, "ss_parts_added": 6 if i < 4 else 1, "ss_launched": i < 4}
                for i in range(10)
            ]
            gap = fc_eval.compute_gpu_transfer_gap(real_rows, gpu_win_rate=0.80, gpu_non_time_win_rate=0.60)
            self.assertAlmostEqual(gap["real_win_rate"], 0.60, places=3)
            self.assertAlmostEqual(gap["win_rate_transfer_gap_pp"], -20.0, places=2)
            self.assertAlmostEqual(gap["non_time_transfer_gap_pp"], -20.0, places=2)

            # Test results.jsonl append
            arm_sum = fc_eval.summarize_arm_rows(real_rows)
            gate = fc_eval.evaluate_promotion_gate(real_rows)
            res_p = td_p / "results.jsonl"
            rec = fc_eval.append_experiment_result(
                res_p,
                run_id="test_gpu_tx",
                run_name="Test GPU Transfer",
                arch="PureCivFormer Tiny-32",
                arm_summary=arm_sum,
                gate=gate,
                manifest={"mode": "gpu_transfer", "engine_hash": "a" * 64, "db_hash": "b" * 64},
            )
            self.assertEqual(rec["id"], "test_gpu_tx")
            self.assertEqual(rec["fair_wr"], 60.0)
            lines = res_p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["id"], "test_gpu_tx")


class TestSaveBankPresets(unittest.TestCase):
    def test_preset_parsing_and_disjoint_seed_ranges(self) -> None:
        ap = sb.build_arg_parser()
        a_mid = ap.parse_args(["--preset", "midgame", "--profile", "v20", "--binary", "/bin/true", "--model", "/tmp/m.cvfc"])
        a_def = ap.parse_args(["--preset", "defense", "--binary", "/bin/true", "--model", "/tmp/m.cvfc"])
        a_spc = ap.parse_args(["--preset", "space", "--binary", "/bin/true", "--model", "/tmp/m.cvfc"])
        self.assertEqual(a_mid.preset, "midgame")
        self.assertEqual(a_def.preset, "defense")
        self.assertEqual(a_spc.preset, "space")

        c19 = sb.get_preset_config("midgame", "v19")
        c20 = sb.get_preset_config("midgame", "v20")
        cdef = sb.get_preset_config("defense")
        cspc = sb.get_preset_config("space")

        # Verify strictly disjoint seed blocks across all 4 save-bank configurations
        ranges = [
            range(c19["default_seed_start"], c19["default_seed_start"] + 500),
            range(c20["default_seed_start"], c20["default_seed_start"] + 500),
            range(cdef["default_seed_start"], cdef["default_seed_start"] + 500),
            range(cspc["default_seed_start"], cspc["default_seed_start"] + 500),
        ]
        for i in range(len(ranges)):
            for j in range(i + 1, len(ranges)):
                self.assertEqual(len(set(ranges[i]) & set(ranges[j])), 0)

    def test_full_64_hex_sha256_validation(self) -> None:
        good = sb.sha256_bytes_64(b"civ5-save-payload")
        self.assertEqual(len(good), 64)
        sb.verify_manifest_sha256([{"save_id": "s1", "sha256": good}])

        for bad in ("", "abc123456789", good[:32], "g" * 64):
            with self.assertRaises(ValueError):
                sb.validate_sha256_64(bad)
            with self.assertRaises(ValueError):
                sb.verify_manifest_sha256([{"save_id": "bad", "sha256": bad}])

    def test_defense_pair_matching_and_space_quota_selection(self) -> None:
        scouts = [
            {
                "ok": True,
                "job": {"rung_name": "fair_prince", "map": "Pangaea.lua", "seed": 8800001},
                "threat_turn": (55, 3, 4, 2),
                "quiet_turns": [],
            },
            {
                "ok": True,
                "job": {"rung_name": "fair_prince", "map": "Pangaea.lua", "seed": 8800002},
                "threat_turn": None,
                "quiet_turns": [(55, 3, 4), (70, 4, 5)],
            },
        ]
        plan = [("fair_prince", "cp", 1, "HANDICAP_PRINCE", 100, 1, 2)]
        jobs = sb.match_defense_pairs(scouts, pair_plan=plan)
        self.assertEqual(len(jobs), 2)
        self.assertEqual({j["tag"] for j in jobs}, {"threatened_border", "peaceful_border"})
        self.assertNotEqual(jobs[0]["seed"], jobs[1]["seed"])
        self.assertEqual(jobs[0]["pair_id"], jobs[1]["pair_id"])

        # Synthetic Space candidate pool covering all 7 strata
        pool = []
        for idx in range(30):
            pool.append({
                "seed": 8910001 + idx,
                "save_t": 40 + (idx % 10),
                "fork_turn": 280 + idx,
                "s0_cp_win": (idx % 2 == 0),
                "ss_first": idx % 5,
                "ss_max_greedy": 5 if idx < 10 else (idx % 5),
                "apollo_first": 0 if idx >= 24 else 1,
                "offered": 5 if idx < 24 else 0,
                "apollo_offered": 3 if idx >= 24 else 0,
                "at_war": (idx >= 20),
                "raw_path": f"/tmp/fake_{idx}.Civ5Save",
            })
        selected = sb.select_space_strata(pool)
        self.assertEqual(len(selected), 20)
        by_strat: Dict[str, int] = {}
        for st, _ in selected:
            by_strat[st] = by_strat.get(st, 0) + 1
        for st, quota in sb.SPACE_STRATUM_QUOTAS:
            self.assertEqual(by_strat.get(st, 0), quota)


class TestRLTelemetryInspector(unittest.TestCase):
    def test_space_funnel_bankrupt_spiral_alert_and_nested_cp_leak(self) -> None:
        episodes = [
            {
                "rung": "fair_prince",
                "victory_type": "TIME",
                "official_end": True,
                "off_win": False,
                "final_turn": 330,
                "final_cities": 5,
                "t100_cities": 4,
                "t100_workers": 2,
                "t200_sci": 165,
                "bankrupt_turns": 42,
                "first_bankrupt_turn": 115,
                "min_gpt": -22.0,
                "unhappy_turns": 18,
                "rocketry_turn": 240,
                "apollo_offered": 2,
                "apollo_picked": 1,
                "apollo_done": True,
                "ss_parts_offered": 10,
                "ss_parts_picked": 4,
                "ss_parts_added": 2,
                "ss_launched": False,
                "audit": {"totals": {"orders_cp_leak": 1 if i == 0 else 0, "unhandled_events": 0}},
            }
            for i in range(8)
        ]

        alerts = tel.evaluate_alerts([], episodes, [], bankrupt_spiral_turns=25.0)
        self.assertTrue(any("BANKRUPT_SPIRAL" in a for a in alerts), f"Expected BANKRUPT_SPIRAL in {alerts}")
        self.assertTrue(any("CP_LEAK_DETECTED" in a for a in alerts), f"Expected CP_LEAK_DETECTED in {alerts}")

        # Verify healthy episodes trigger ZERO alerts
        healthy = [dict(e, bankrupt_turns=6, audit={"totals": {"orders_cp_leak": 0, "unhandled_events": 0}}) for e in episodes]
        self.assertEqual(tel.evaluate_alerts([], healthy, [], bankrupt_spiral_turns=25.0), [])

        sf = tel.summarize_space_funnel(episodes)
        self.assertEqual(sf["apollo_done_n"], 8)
        self.assertEqual(sf["ss_offered"], 80)
        self.assertEqual(sf["ss_picked"], 32)
        self.assertAlmostEqual(sf["ss_pick_rate_pct"], 40.0, places=1)
        self.assertAlmostEqual(sf["ss_added_mean"], 2.0, places=2)

        # CLI end-to-end check on temporary work_dir
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "telemetry"
            tdir.mkdir(parents=True)
            with open(tdir / "metrics_episodes.jsonl", "w", encoding="utf-8") as fp:
                for e in episodes:
                    fp.write(json.dumps(e) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = tel.main([td])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("SPACE_FUNNEL", out)
            self.assertIn("BANKRUPT_SPIRAL", out)
            self.assertIn("LOSS_CAUSES", out)
            self.assertIn("economy_bankruptcy", out)


if __name__ == "__main__":
    unittest.main()
