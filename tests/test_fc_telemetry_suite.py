#!/usr/bin/env python3
"""Comprehensive unit tests for:
  1. `scripts/fc_otel_trace.py` (OpenTelemetry + Google Cloud Trace correlator)
  2. `scripts/fc_real_bnw_rl.py` (Enhanced CleanRL + CivRL diagnostics)
  3. `scripts/fc_fun_eval.py` (AlphaStar-style matchup table + blind human fun evaluator)
"""
from __future__ import annotations

import builtins
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_fun_eval as fun_eval  # noqa: E402
import fc_otel_trace as otel  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402


class TestOtelTraceCorrelator(unittest.TestCase):
    def test_w3c_id_generation_and_validation(self) -> None:
        tid = otel.generate_trace_id()
        sid = otel.generate_span_id()
        self.assertEqual(len(tid), 32)
        self.assertEqual(len(sid), 16)
        self.assertTrue(otel.is_valid_trace_id(tid))
        self.assertTrue(otel.is_valid_span_id(sid))
        self.assertFalse(otel.is_valid_trace_id("0" * 32))
        self.assertFalse(otel.is_valid_span_id("0" * 16))
        self.assertFalse(otel.is_valid_trace_id("not-hex"))
        self.assertFalse(otel.is_valid_span_id("1234"))

        with self.assertRaises(ValueError):
            otel.LabTracer(trace_id="bad_trace_id")
        with self.assertRaises(ValueError):
            otel.LabTracer(parent_span_id="bad_span")

    def test_parent_child_span_tree_and_cloud_trace_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "otel_traces.jsonl"
            tracer = otel.LabTracer(
                run_id="run_wave42",
                project="civ5-prod-gcp",
                trace_file=trace_file,
                service_name="civ5-agent",
            )
            with tracer.span("agent.wave", {"wave": 42}) as root_sp:
                with tracer.span("worker.collect", {"seed": 1001}) as w_sp:
                    w_sp.set_attribute("games", 8)
                with tracer.span("replay.verify", {"replay": "g1.fct1"}) as r_sp:
                    r_sp.add_event("checkpoint_loaded")

            spans = otel.load_spans(trace_file, run_id="run_wave42")
            self.assertEqual(len(spans), 3)

            by_name = {s["name"]: s for s in spans}
            root = by_name["agent.wave"]
            worker = by_name["worker.collect"]
            replay = by_name["replay.verify"]

            # Standard OpenTelemetry fields
            for sp in spans:
                self.assertEqual(sp["trace_id"], tracer.trace_id)
                self.assertEqual(sp["run_id"], "run_wave42")
                self.assertTrue(otel.is_valid_span_id(sp["span_id"]))
                self.assertLessEqual(sp["start_time_unix_nano"], sp["end_time_unix_nano"])
                self.assertEqual(sp["status"]["code"], "OK")
                # Google Cloud Logging / Trace correlation fields
                self.assertEqual(
                    sp["logging.googleapis.com/trace"],
                    f"projects/civ5-prod-gcp/traces/{tracer.trace_id}",
                )
                self.assertEqual(sp["logging.googleapis.com/spanId"], sp["span_id"])
                self.assertTrue(sp["logging.googleapis.com/trace_sampled"])

            self.assertIsNone(root["parent_span_id"])
            self.assertEqual(worker["parent_span_id"], root["span_id"])
            self.assertEqual(replay["parent_span_id"], root["span_id"])
            self.assertEqual(worker["span_id"], w_sp.span_id)
            self.assertEqual(root["span_id"], root_sp.span_id)
            self.assertEqual(worker["attributes"]["games"], 8)
            self.assertEqual(len(replay["events"]), 1)

            tree = otel.build_span_tree(spans)
            self.assertEqual(len(tree), 1)
            self.assertEqual(tree[0]["span"]["name"], "agent.wave")
            self.assertEqual([c["span"]["name"] for c in tree[0]["children"]], ["worker.collect", "replay.verify"])

    def test_exception_marks_span_error_and_reraises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "otel_traces.jsonl"
            tracer = otel.LabTracer(run_id="run_err", trace_file=trace_file)
            with self.assertRaises(RuntimeError):
                with tracer.span("worker.crash"):
                    raise RuntimeError("boom_preempted")

            spans = otel.load_spans(trace_file, run_id="run_err")
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0]["status"]["code"], "ERROR")
            self.assertIn("boom_preempted", spans[0]["status"]["message"])
            self.assertEqual(spans[0]["attributes"]["exception.type"], "RuntimeError")
            self.assertIsNone(spans[0]["logging.googleapis.com/trace"])

    def test_child_env_cross_process_propagation_and_query_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "otel_traces.jsonl"
            # Add an unrelated run to verify query filtering
            other = otel.LabTracer(run_id="run_other", trace_file=trace_file)
            with other.span("unrelated.step"):
                pass

            parent = otel.LabTracer(
                run_id="run_e2e_007",
                project="menlo-civ-lab",
                trace_file=trace_file,
            )
            with parent.span("agent.dispatch", {"stage": "collect"}) as dispatch_sp:
                c_env = parent.child_env()
                self.assertEqual(c_env[otel.ENV_RUN_ID], "run_e2e_007")
                self.assertEqual(c_env[otel.ENV_TRACE_ID], parent.trace_id)
                self.assertEqual(c_env[otel.ENV_PARENT_SPAN_ID], dispatch_sp.span_id)
                self.assertEqual(c_env["TRACEPARENT"], f"00-{parent.trace_id}-{dispatch_sp.span_id}-01")

                # Launch a real child Python process that reads child_env via LabTracer.from_env()
                child_code = "\n".join(
                    [
                        "import sys",
                        f"sys.path.insert(0, {str(_SCRIPTS_ROOT)!r})",
                        "import fc_otel_trace as ot",
                        "t = ot.LabTracer.from_env(service_name='civ5-worker')",
                        "with t.span('worker.game', {'seed': 77}):",
                        "    with t.span('replay.export', {'turns': 330}):",
                        "        pass",
                    ]
                )
                proc = subprocess.run(
                    [sys.executable, "-c", child_code],
                    env=c_env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(proc.returncode, 0)

            # Verify CLI `query --run-id` prints linked parent -> worker -> replay tree
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = otel.main(["query", "--run-id", "run_e2e_007", "--trace-file", str(trace_file)])
            self.assertEqual(rc, 0)
            rendered = buf.getvalue()
            self.assertIn("run_e2e_007", rendered)
            self.assertIn(f"projects/menlo-civ-lab/traces/{parent.trace_id}", rendered)
            self.assertIn("agent.dispatch", rendered)
            self.assertIn("worker.game", rendered)
            self.assertIn("replay.export", rendered)
            self.assertNotIn("unrelated.step", rendered)

            # Verify JSON output structure and exact parent linkage across processes
            buf_j = io.StringIO()
            with redirect_stdout(buf_j):
                rc_j = otel.main(["query", "--run-id", "run_e2e_007", "--trace-file", str(trace_file), "--json"])
            self.assertEqual(rc_j, 0)
            payload = json.loads(buf_j.getvalue())
            self.assertEqual(payload["count"], 3)
            self.assertEqual(len(payload["tree"]), 1)
            root_node = payload["tree"][0]
            self.assertEqual(root_node["span"]["name"], "agent.dispatch")
            self.assertEqual(len(root_node["children"]), 1)
            worker_node = root_node["children"][0]
            self.assertEqual(worker_node["span"]["name"], "worker.game")
            self.assertEqual(worker_node["span"]["parent_span_id"], dispatch_sp.span_id)
            self.assertEqual(worker_node["children"][0]["span"]["name"], "replay.export")

            # Missing run_id returns exit code 1
            buf_miss = io.StringIO()
            with redirect_stdout(buf_miss):
                rc_miss = otel.main(["query", "--run-id", "does_not_exist", "--trace-file", str(trace_file)])
            self.assertEqual(rc_miss, 1)


class TestRLDiagnosticsHelpers(unittest.TestCase):
    def test_policy_drift_by_subsystem_zero_analytical_and_masked(self) -> None:
        # 3 samples: sub 0 (zero drift), sub 1 (analytical drift), sub 14 (analytical drift)
        ref_logits = torch.tensor(
            [
                [1.0, 2.0, 3.0, 999.0],   # sub 0: slot 3 masked out
                [0.0, 0.0, 500.0, 500.0], # sub 1: uniform over 2 legal actions
                [2.0, 0.0, -50.0, 100.0], # sub 14: 2 legal actions
            ],
            dtype=torch.float32,
        )
        pol_logits = torch.tensor(
            [
                [1.0, 2.0, 3.0, -999.0],  # identical on legal slots -> exact 0.0 KL
                [2.0, 0.0, -500.0, 0.0],  # drifted on legal slots [0, 1]
                [0.0, 2.0, 50.0, -100.0], # reversed logits on legal slots [0, 1]
            ],
            dtype=torch.float32,
        )
        cand_mask = torch.tensor(
            [
                [True, True, True, False],
                [True, True, False, False],
                [True, True, False, False],
            ],
            dtype=torch.bool,
        )
        sub_ids = torch.tensor([0, 1, 14], dtype=torch.uint8)

        drift = bnw_rl.compute_policy_drift_by_subsystem(pol_logits, ref_logits, cand_mask, sub_ids)
        self.assertEqual(set(drift.keys()), set(range(15)))
        self.assertAlmostEqual(drift[0], 0.0, places=6)

        # Analytical KL(p_ref || p_pol) for sub 1:
        # p_ref = [0.5, 0.5], p_pol = softmax([2, 0]) = [e^2/(e^2+1), 1/(e^2+1)]
        p1 = math.exp(2.0) / (math.exp(2.0) + 1.0)
        p2 = 1.0 / (math.exp(2.0) + 1.0)
        expected_kl_sub1 = 0.5 * math.log(0.5 / p1) + 0.5 * math.log(0.5 / p2)
        self.assertAlmostEqual(drift[1], expected_kl_sub1, places=5)

        # Analytical KL for sub 14: p_ref = [p1, p2], p_pol = [p2, p1] -> (p1 - p2) * log(p1 / p2)
        expected_kl_sub14 = (p1 - p2) * math.log(p1 / p2)
        self.assertAlmostEqual(drift[14], expected_kl_sub14, places=5)

        # Unpopulated subsystems must be None
        for empty_sid in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
            self.assertIsNone(drift[empty_sid])

        # NumPy inputs must match torch inputs identically
        drift_np = bnw_rl.compute_policy_drift_by_subsystem(
            pol_logits.numpy(), ref_logits.numpy(), cand_mask.numpy(), sub_ids.numpy()
        )
        self.assertEqual(drift, drift_np)

    def test_outcome_flip_fraction(self) -> None:
        # Group 10: [True, False, False] -> FLIPPED
        # Group 20: [False, False] -> NOT flipped
        # Group 30: [True, True, False] -> FLIPPED
        # Group 40: [True] -> singleton, excluded from eligible groups
        gids = torch.tensor([10, 10, 10, 20, 20, 30, 30, 30, 40], dtype=torch.long)
        outcomes = torch.tensor([1, 0, 0, 0, 0, 1, 1, 0, 1], dtype=torch.int8)

        stats = bnw_rl.compute_outcome_flip_stats(gids, outcomes)
        self.assertEqual(stats["total_groups"], 4)
        self.assertEqual(stats["eligible_groups"], 3)
        self.assertEqual(stats["flipped_groups"], 2)
        self.assertAlmostEqual(stats["fraction_groups_with_outcome_flip"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(bnw_rl.compute_outcome_flip_fraction(gids, outcomes), 2.0 / 3.0, places=9)

        # Works with tuple keys (diff, seed) & tuple outcomes (won, vtype)
        tuple_frac = bnw_rl.compute_outcome_flip_fraction(
            [("deity", 1), ("deity", 1), ("deity", 2), ("deity", 2)],
            [(True, "SCIENCE"), (False, "NONE"), (False, "NONE"), (False, "NONE")],
        )
        self.assertAlmostEqual(tuple_frac, 0.5, places=9)

        # Edge cases: empty or all singletons -> 0.0
        self.assertEqual(bnw_rl.compute_outcome_flip_fraction([], []), 0.0)
        self.assertEqual(bnw_rl.compute_outcome_flip_fraction([1, 2, 3], [0, 1, 0]), 0.0)

    def test_explained_variance(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        # Perfect prediction -> 1.0
        self.assertAlmostEqual(bnw_rl.compute_explained_variance(y_true, y_true), 1.0, places=7)
        # Constant mean prediction -> 0.0
        self.assertAlmostEqual(
            bnw_rl.compute_explained_variance(np.full_like(y_true, y_true.mean()), y_true), 0.0, places=7
        )
        # Half-scaled prediction: Var(y - 0.5y) / Var(y) = 0.25 -> EV = 0.75
        self.assertAlmostEqual(
            bnw_rl.compute_explained_variance(torch.tensor(0.5 * y_true), torch.tensor(y_true)), 0.75, places=6
        )
        # Inverted prediction -> negative EV
        self.assertLess(bnw_rl.compute_explained_variance(-y_true, y_true), 0.0)
        # Constant y_true -> safe 0.0 (no NaN/ZeroDivisionError)
        self.assertEqual(bnw_rl.compute_explained_variance([1.0, 1.0, 1.0], [2.0, 2.0, 2.0]), 0.0)

    def test_unique_decisions_vs_optimizer_samples_and_tb_fallback(self) -> None:
        r1 = bnw_rl.compute_sample_reuse_stats(unique_decisions=1000, optimizer_samples=4000)
        self.assertEqual(r1["unique_decisions"], 1000)
        self.assertEqual(r1["optimizer_samples"], 4000)
        self.assertAlmostEqual(r1["sample_reuse_ratio"], 4.0, places=4)

        r_zero = bnw_rl.compute_sample_reuse_stats(unique_decisions=0, optimizer_samples=0)
        self.assertEqual(r_zero["sample_reuse_ratio"], 0.0)

        # Explicit decision_id deduplication vs row count fallback
        self.assertEqual(bnw_rl.count_unique_decisions({"decision_id": np.array([1, 1, 2, 3, 3])}), 3)
        self.assertEqual(bnw_rl.count_unique_decisions({"sub_id": np.zeros(25, dtype=np.uint8)}), 25)

        # Optional TensorBoard writer gracefully no-ops when disabled or tensorboard missing
        w_off = bnw_rl.create_tb_writer("")
        self.assertFalse(w_off.enabled)
        w_off.add_scalar("test/x", 1.0, 1)
        w_off.flush()
        w_off.close()

        real_import = builtins.__import__

        def _fail_tb_import(name, *args, **kwargs):
            if name == "torch.utils.tensorboard":
                raise ImportError("No module named tensorboard")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(builtins, "__import__", side_effect=_fail_tb_import):
                w_missing = bnw_rl.create_tb_writer(str(Path(tmp) / "tb"))
                self.assertFalse(w_missing.enabled)
                w_missing.add_scalar("losses/pg_loss", 0.1, 1)
                w_missing.close()

        # Run-ID & trace-ID resolution from env
        with mock.patch.dict(
            os.environ,
            {"CIV5_LAB_RUN_ID": "run_env_99", "CIV5_OTEL_TRACE_ID": "a" * 32},
            clear=False,
        ):
            rid, tid = bnw_rl._resolve_run_trace_context("")
            self.assertEqual(rid, "run_env_99")
            self.assertEqual(tid, "a" * 32)
            rid_ovr, _ = bnw_rl._resolve_run_trace_context("run_cli_override")
            self.assertEqual(rid_ovr, "run_cli_override")


class TestFunEvalAndMatchupTable(unittest.TestCase):
    def test_matchup_table_detects_worst_exploit_archetype_despite_high_elo(self) -> None:
        # Finalist A has higher Elo (1820) and 65% overall win rate, BUT gets exploited by early_attacker (20% W / 80% L)!
        # Finalist B has slightly lower Elo (1780) and 60% overall win rate, with NO exploitable hole (>=55% vs all).
        eval_rows = []
        # Finalist A: 5 games per archetype (20 total)
        for _ in range(1):
            eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "early_attacker", "outcome": "win", "overall_elo": 1820})
        for _ in range(4):
            eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "early_attacker", "outcome": "loss", "overall_elo": 1820})
        for _ in range(4):
            eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "fast_science", "outcome": "win", "overall_elo": 1820})
        eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "fast_science", "outcome": "draw", "overall_elo": 1820})
        for _ in range(4):
            eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "naval", "won": True, "overall_elo": 1820})
        eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "naval", "won": False, "overall_elo": 1820})
        for _ in range(4):
            eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "diplomatic_rival", "outcome": "win", "overall_elo": 1820})
        eval_rows.append({"checkpoint": "v23_finalist_A", "opponent_archetype": "diplomatic_rival", "outcome": "loss", "overall_elo": 1820})

        # Finalist B: balanced 3W-1L-1D (60% win, 20% loss, 20% draw) on every archetype
        for arch in fun_eval.CANONICAL_ARCHETYPES:
            for outcome in ("win", "win", "win", "loss", "draw"):
                eval_rows.append({"checkpoint": "v23_finalist_B", "opponent_archetype": arch, "outcome": outcome, "overall_elo": 1780})

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "archetype_eval.jsonl"
            json_out = Path(tmp) / "matchup.json"
            md_out = Path(tmp) / "matchup.md"
            jsonl_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = fun_eval.main(
                    [
                        "matchup",
                        "--eval-jsonl", str(jsonl_path),
                        "--exploit-threshold", "50.0",
                        "--json-out", str(json_out),
                        "--md-out", str(md_out),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(json_out.read_text(encoding="utf-8"))
            md = md_out.read_text(encoding="utf-8")

            by_c = {c["checkpoint"]: c for c in rep["checkpoints"]}
            fa = by_c["v23_finalist_A"]
            fb = by_c["v23_finalist_B"]

            self.assertEqual(fa["overall"]["win_pct"], 65.0)
            self.assertEqual(fa["overall"]["loss_pct"], 30.0)
            self.assertEqual(fa["overall"]["draw_pct"], 5.0)
            self.assertEqual(fa["worst_exploit_archetype"], "early_attacker")
            self.assertEqual(fa["worst_exploit_win_pct"], 20.0)
            self.assertEqual(fa["worst_exploit_loss_pct"], 80.0)
            self.assertTrue(fa["is_exploitable"])

            self.assertEqual(fb["overall"]["win_pct"], 60.0)
            self.assertEqual(fb["overall"]["draw_pct"], 20.0)
            self.assertFalse(fb["is_exploitable"])

            self.assertIn("early_attacker", md)
            self.assertIn("[EXPLOITABLE]", md)

    def test_blind_human_session_randomization_unblinding_and_fow_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpts = ["ckpt_v22_base.cvfc", "ckpt_v23_rl_cand.cvfc", "ckpt_v23_cf_cand.cvfc"]

            # Create 5 blinded sessions (one per human playtester) with distinct seeds so alias order randomizes
            session_files = []
            seen_orders = set()
            for idx in range(5):
                sid = f"playtest_p{idx + 1}"
                created = fun_eval.create_blind_session(
                    ckpts,
                    tmp_dir,
                    session_id=sid,
                    seed=100 + idx,
                )
                sf = Path(created["session_file"])
                kf = Path(created["sealed_keymap_file"])
                session_files.append(sf)

                # Blind session file must NEVER leak real checkpoint names!
                raw_blind = sf.read_text(encoding="utf-8")
                for real_c in ckpts:
                    self.assertNotIn(real_c, raw_blind)

                manifest = json.loads(sf.read_text(encoding="utf-8"))
                self.assertEqual(manifest["aliases"], ["Opponent-A", "Opponent-B", "Opponent-C"])
                self.assertEqual(tuple(manifest["questions"]), fun_eval.FUN_QUESTIONS)

                keymap = json.loads(kf.read_text(encoding="utf-8"))
                seen_orders.add(tuple(keymap["alias_to_checkpoint"][a] for a in manifest["aliases"]))
                self.assertEqual(set(keymap["alias_to_checkpoint"].values()), set(ckpts))

                # Lookup which blind alias corresponds to which real checkpoint (simulating lab harness)
                c2a = keymap["checkpoint_to_alias"]
                alias_rl = c2a["ckpt_v23_rl_cand.cvfc"]
                alias_cf = c2a["ckpt_v23_cf_cand.cvfc"]
                alias_base = c2a["ckpt_v22_base.cvfc"]

                # Validation check on first session: bad tag & bad alias must fail cleanly
                if idx == 0:
                    with self.assertRaises(ValueError):
                        fun_eval.record_fun_response(
                            sf,
                            player_id="bad_player",
                            skill_level="emperor",
                            games=[],
                            q1_rematch_choice="Opponent-Z",
                        )
                    with self.assertRaises(ValueError):
                        fun_eval.record_fun_response(
                            sf,
                            player_id="bad_player",
                            skill_level="emperor",
                            games=[],
                            q1_rematch_choice=alias_cf,
                            bookmarks=[{"alias": alias_cf, "turn": 45, "tag": "invalid_tag", "note": "x"}],
                        )

                # Record real player responses: all 5 flag repeated trade demand against ckpt_v23_rl_cand,
                # and 4 of 5 pick ckpt_v23_cf_cand for a rematch!
                rematch_alias = alias_cf if idx < 4 else alias_base
                skill = ("emperor", "deity", "king", "emperor", "immortal")[idx]
                seat = idx % 2  # mix human seat 0 and seat 1 to verify FoW --seat propagation
                fun_eval.record_fun_response(
                    sf,
                    player_id=f"human_{idx + 1}",
                    skill_level=skill,
                    games=[
                        {"alias": alias_base, "human_won": True, "replay_path": f"replays/p{idx+1}_base.fct1", "human_seat": seat},
                        {"alias": alias_rl, "human_won": (idx % 2 == 0), "replay_path": f"replays/p{idx+1}_rl.fct1", "human_seat": seat},
                        {"alias": alias_cf, "human_won": False, "replay_path": f"replays/p{idx+1}_cf.fct1", "human_seat": seat},
                    ],
                    q1_rematch_choice=rematch_alias,
                    q2_plan_change={
                        "alias": alias_cf,
                        "turn": 80 + idx,
                        "action": "pivoted from wonders to composite bowmen defense",
                    },
                    q3_unfair_or_repetitive={
                        "alias": alias_rl,
                        "turn": 110 + idx,
                        "category": "repeated_trade_demand",
                        "note": "Repeated trade demand every single turn",
                    },
                    bookmarks=[
                        {
                            "alias": alias_cf,
                            "turn": 80 + idx,
                            "tag": "rethought_plan",
                            "note": "Flanking army forced defense pivot",
                        },
                        {
                            "alias": alias_cf,
                            "turn": 140 + idx,
                            "tag": "surprising",
                            "note": "Unexpected naval landing on coastal capital",
                        },
                        {
                            "alias": alias_rl,
                            "turn": 110 + idx,
                            "tag": "unfair_or_repetitive",
                            "note": "Repeated trade demand",
                            "category": "repeated_trade_demand",
                        },
                    ],
                )

            # Across 5 distinct seeds over 3! = 6 permutations, order must actually randomize
            self.assertGreater(len(seen_orders), 1)

            # Run CLI `fun-summary` over the session directory
            out_json = tmp_dir / "fun_summary.json"
            out_md = tmp_dir / "fun_summary.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = fun_eval.main(
                    [
                        "fun-summary",
                        "--session-dir", str(tmp_dir),
                        "--min-recurring", "3",
                        "--json-out", str(out_json),
                        "--md-out", str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads(out_json.read_text(encoding="utf-8"))
            md = out_md.read_text(encoding="utf-8")

            self.assertEqual(summary["n_sessions"], 5)
            self.assertEqual(summary["n_responses"], 5)

            # Top rematch choice after unblinding must be ckpt_v23_cf_cand.cvfc (4/5 = 80%)
            by_ckpt = {c["checkpoint"]: c for c in summary["checkpoints"]}
            self.assertEqual(by_ckpt["ckpt_v23_cf_cand.cvfc"]["rematch_votes"], 4)
            self.assertAlmostEqual(by_ckpt["ckpt_v23_cf_cand.cvfc"]["rematch_rate_pct"], 80.0)
            self.assertEqual(by_ckpt["ckpt_v23_cf_cand.cvfc"]["bookmark_counts"]["rethought_plan"], 5)
            self.assertEqual(by_ckpt["ckpt_v23_cf_cand.cvfc"]["bookmark_counts"]["surprising"], 5)
            self.assertEqual(by_ckpt["ckpt_v23_rl_cand.cvfc"]["bookmark_counts"]["unfair_or_repetitive"], 5)

            # Recurring complaint detector catches all 5 players flagging repeated_trade_demand on ckpt_v23_rl_cand
            self.assertEqual(len(summary["recurring_complaints"]), 1)
            rc_item = summary["recurring_complaints"][0]
            self.assertEqual(rc_item["checkpoint"], "ckpt_v23_rl_cand.cvfc")
            self.assertEqual(rc_item["complaint_key"], "repeated_trade_demand")
            self.assertEqual(rc_item["player_count"], 5)
            self.assertEqual(rc_item["flag_count"], 5)

            # Every marked turn links directly to `./scripts/lab inspect --game <replay> --turn <T> --seat <human_seat>`
            self.assertEqual(len(summary["marked_turns"]), 15)
            for m in summary["marked_turns"]:
                expected_cmd = (
                    f"./scripts/lab inspect --game {m['replay_path']} --turn {m['turn']} --seat {m['human_seat']}"
                )
                self.assertEqual(m["inspect_cmd"], expected_cmd)
                self.assertIn(expected_cmd, md)

            # Verify human_seat=1 appears for odd-indexed players
            self.assertIn("./scripts/lab inspect --game replays/p2_rl.fct1 --turn 111 --seat 1", md)
            self.assertIn("flagged by **5 players**", md)

    def test_fun_session_cli_create_and_record_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            buf_c = io.StringIO()
            with redirect_stdout(buf_c):
                rc_c = fun_eval.main(
                    [
                        "fun-session", "create",
                        "--checkpoints", "cp_alpha,cp_beta",
                        "--out-dir", str(tmp_dir),
                        "--session-id", "cli_sess_1",
                        "--seed", "7",
                    ]
                )
            self.assertEqual(rc_c, 0)
            created = json.loads(buf_c.getvalue())
            sf = created["session_file"]

            buf_r = io.StringIO()
            with redirect_stdout(buf_r):
                rc_r = fun_eval.main(
                    [
                        "fun-session", "record",
                        "--session-file", sf,
                        "--player-id", "tester_1",
                        "--skill-level", "king",
                        "--rematch-choice", "Opponent-A",
                        "--games-json", json.dumps([
                            {"alias": "Opponent-A", "human_won": False, "replay_path": "g_a.fct1", "human_seat": 0},
                            {"alias": "Opponent-B", "human_won": True, "replay_path": "g_b.fct1", "human_seat": 0},
                        ]),
                        "--bookmarks-json", json.dumps([
                            {"alias": "Opponent-A", "turn": 62, "tag": "surprising", "note": "Smart citadel placement"}
                        ]),
                    ]
                )
            self.assertEqual(rc_r, 0)
            rec = json.loads(buf_r.getvalue())
            self.assertEqual(rec["player_id"], "tester_1")

            buf_s = io.StringIO()
            with redirect_stdout(buf_s):
                rc_s = fun_eval.main(
                    ["fun-summary", "--session-file", sf, "--format", "json"]
                )
            self.assertEqual(rc_s, 0)
            summary = json.loads(buf_s.getvalue())
            self.assertEqual(summary["n_responses"], 1)
            self.assertEqual(
                summary["marked_turns"][0]["inspect_cmd"],
                "./scripts/lab inspect --game g_a.fct1 --turn 62 --seat 0",
            )


if __name__ == "__main__":
    unittest.main()
