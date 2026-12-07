#!/usr/bin/env python3
"""Unit tests for `scripts/fc_lab_ledger.py` and `scripts/fc_async_pipeline.py`."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_async_pipeline as pipe  # noqa: E402
import fc_lab_ledger as ledger  # noqa: E402


class TestFcLabLedger(unittest.TestCase):
    def test_zero_confirmed_improvements_safe_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "lab_velocity_ledger.jsonl"
            rec = ledger.create_wave_record(
                wave_id="w16_gate0",
                candidate="armD_v22_ab",
                parent_champion="armD_v21",
                wall_minutes=14.5,
                compute_usd=0.22,
                confirmed_improvement=False,
                control_runs_reused=36,
                false_negative_audits=1,
                unassisted_official_wins={
                    "King": {
                        "n_games": 36,
                        "official_non_time_wins": 18,
                        "official_time_wins": 3,
                        "unfinished_t360": 2,
                        "cp_leak": 0,
                    },
                    "Deity": {
                        "n_games": 36,
                        "official_non_time_wins": 0,
                        "official_time_wins": 0,
                        "unfinished_t360": 1,
                        "cp_leak": 0,
                    },
                },
            )
            ledger.append_wave_record(lp, rec)
            loaded = ledger.load_ledger(lp)
            self.assertEqual(len(loaded), 1)

            summary = ledger.compute_ledger_summary(loaded, rolling_window=5)
            cum = summary["cumulative"]
            rol = summary["rolling"]
            self.assertEqual(cum["confirmed_improvements"], 0)
            self.assertIsNone(cum["minutes_per_confirmed_improvement"])
            self.assertIsNone(cum["usd_per_confirmed_improvement"])
            self.assertEqual(
                cum["minutes_per_confirmed_improvement_display"],
                "N/A (0 confirmed improvements yet)",
            )
            self.assertEqual(
                cum["usd_per_confirmed_improvement_display"],
                "N/A (0 confirmed improvements yet)",
            )
            self.assertEqual(
                rol["minutes_per_confirmed_improvement_display"],
                "N/A (0 confirmed improvements yet)",
            )

            md = ledger.render_markdown_dashboard(loaded)
            self.assertIn("N/A (0 confirmed improvements yet)", md)
            self.assertIn("**King**", md)
            self.assertIn("**Deity**", md)
            self.assertIn("Unfinished T360 Cutoffs", md)

    def test_confirmed_improvement_rate_math_and_difficulty_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            # Wave 1: unconfirmed screening wave
            ledger.append_wave_record(
                lp,
                ledger.create_wave_record(
                    wave_id="w1",
                    candidate="cand_a",
                    parent_champion="armD",
                    wall_minutes=20.0,
                    compute_usd=0.40,
                    confirmed_improvement=False,
                    control_runs_reused=18,
                    false_negative_audits=1,
                    unassisted_official_wins={
                        "Prince": {
                            "n_games": 12,
                            "official_non_time_wins": 10,
                            "official_time_wins": 1,
                            "unfinished_t360": 0,
                            "cp_leak": 0,
                        }
                    },
                ),
            )
            # Wave 2: confirmed improvement (virgin gate + Holm-Bonferroni + cp_leak=0)
            ledger.append_wave_record(
                lp,
                ledger.create_wave_record(
                    wave_id="w2",
                    candidate="cand_b",
                    parent_champion="armD",
                    wall_minutes=30.0,
                    compute_usd=0.60,
                    confirmed_improvement=True,
                    paired_virgin_gate_passed=True,
                    holm_bonferroni_passed=True,
                    raw_p_value=0.004,
                    adjusted_p_value=0.016,
                    control_runs_reused=36,
                    false_negative_audits=0,
                    unassisted_official_wins={
                        "King": {
                            "n_games": 36,
                            "official_non_time_wins": 24,
                            "official_time_wins": 3,
                            "unfinished_t360": 1,
                            "cp_leak": 0,
                        },
                        "Emperor": {
                            "n_games": 36,
                            "official_non_time_wins": 12,
                            "official_time_wins": 2,
                            "unfinished_t360": 2,
                            "cp_leak": 0,
                        },
                        "Deity": {
                            "n_games": 36,
                            "official_non_time_wins": 2,
                            "official_time_wins": 0,
                            "unfinished_t360": 3,
                            "cp_leak": 0,
                        },
                    },
                ),
            )
            # Wave 3: confirmed improvement
            ledger.append_wave_record(
                lp,
                ledger.create_wave_record(
                    wave_id="w3",
                    candidate="cand_c",
                    parent_champion="cand_b",
                    wall_minutes=10.0,
                    compute_usd=0.20,
                    confirmed_improvement=True,
                    paired_virgin_gate_passed=True,
                    holm_bonferroni_passed=True,
                    raw_p_value=0.002,
                    adjusted_p_value=0.008,
                    control_runs_reused=36,
                    false_negative_audits=2,
                    unassisted_official_wins={
                        "King": {
                            "n_games": 36,
                            "official_non_time_wins": 27,
                            "official_time_wins": 2,
                            "unfinished_t360": 0,
                            "cp_leak": 0,
                        },
                        "Deity": {
                            "n_games": 36,
                            "official_non_time_wins": 5,
                            "official_time_wins": 1,
                            "unfinished_t360": 2,
                            "cp_leak": 0,
                        },
                    },
                ),
            )

            records = ledger.load_ledger(lp)
            # Cumulative: 60 min / 2 = 30.0 min/imp; $1.20 / 2 = $0.60/imp
            # Rolling (window=2 -> w2+w3): 40 min / 2 = 20.0 min/imp; $0.80 / 2 = $0.40/imp
            summary = ledger.compute_ledger_summary(records, rolling_window=2)
            cum = summary["cumulative"]
            rol = summary["rolling"]

            self.assertEqual(cum["confirmed_improvements"], 2)
            self.assertAlmostEqual(cum["minutes_per_confirmed_improvement"], 30.0, places=4)
            self.assertAlmostEqual(cum["usd_per_confirmed_improvement"], 0.60, places=6)
            self.assertEqual(cum["control_runs_reused"], 90)
            self.assertEqual(cum["false_negative_audits"], 3)

            self.assertEqual(rol["n_waves"], 2)
            self.assertEqual(rol["confirmed_improvements"], 2)
            self.assertAlmostEqual(rol["minutes_per_confirmed_improvement"], 20.0, places=4)
            self.assertAlmostEqual(rol["usd_per_confirmed_improvement"], 0.40, places=6)

            # Difficulty breakdown separates Non-Time, Time, and Unfinished T360
            self.assertEqual(summary["latest_confirmed_wave_id"], "w3")
            king = summary["latest_confirmed_wins_by_difficulty"]["King"]
            deity = summary["latest_confirmed_wins_by_difficulty"]["Deity"]
            self.assertEqual(king["official_non_time_wins"], 27)
            self.assertEqual(king["official_time_wins"], 2)
            self.assertEqual(king["official_total_wins"], 29)
            self.assertEqual(king["unfinished_t360"], 0)
            self.assertAlmostEqual(king["non_time_win_rate_pct"], 75.0, places=2)
            self.assertEqual(deity["official_non_time_wins"], 5)
            self.assertEqual(deity["official_time_wins"], 1)
            self.assertEqual(deity["official_total_wins"], 6)
            self.assertEqual(deity["unfinished_t360"], 2)
            self.assertEqual(deity["losses_or_other"], 28)

    def test_strict_cp_leak_and_gate_block_confirmed_improvement(self) -> None:
        # 1. cp_leak > 0 MUST block confirmed_improvement=True even if stats gates passed
        with self.assertRaises(ledger.LedgerValidationError) as ctx:
            ledger.create_wave_record(
                wave_id="w_bad_leak",
                candidate="leaky_cand",
                parent_champion="armD",
                wall_minutes=15.0,
                compute_usd=0.30,
                confirmed_improvement=True,
                paired_virgin_gate_passed=True,
                holm_bonferroni_passed=True,
                adjusted_p_value=0.005,
                unassisted_official_wins={
                    "King": {
                        "n_games": 36,
                        "official_non_time_wins": 25,
                        "official_time_wins": 1,
                        "unfinished_t360": 0,
                        "cp_leak": 1,
                    }
                },
            )
        self.assertIn("cp_leak == 0", str(ctx.exception))

        # 2. Missing Holm-Bonferroni gate blocks confirmed_improvement=True
        with self.assertRaises(ledger.LedgerValidationError):
            ledger.create_wave_record(
                wave_id="w_no_hb",
                candidate="cand_no_hb",
                parent_champion="armD",
                wall_minutes=10.0,
                compute_usd=0.20,
                confirmed_improvement=True,
                paired_virgin_gate_passed=True,
                holm_bonferroni_passed=False,
            )

        # 3. Missing paired virgin gate blocks confirmed_improvement=True
        with self.assertRaises(ledger.LedgerValidationError):
            ledger.create_wave_record(
                wave_id="w_no_virgin",
                candidate="cand_no_virgin",
                parent_champion="armD",
                wall_minutes=10.0,
                compute_usd=0.20,
                confirmed_improvement=True,
                paired_virgin_gate_passed=False,
                holm_bonferroni_passed=True,
            )

        # 4. adjusted_p_value > alpha blocks confirmed_improvement=True even if flag set
        with self.assertRaises(ledger.LedgerValidationError):
            ledger.create_wave_record(
                wave_id="w_bad_p",
                candidate="cand_bad_p",
                parent_champion="armD",
                wall_minutes=10.0,
                compute_usd=0.20,
                confirmed_improvement=True,
                paired_virgin_gate_passed=True,
                holm_bonferroni_passed=True,
                adjusted_p_value=0.08,
                alpha=0.05,
            )

        # 5. Tampered JSONL row with cp_leak>0 & confirmed=True is excluded on summary audit
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "tampered.jsonl"
            tampered_row = {
                "wave_id": "w_tampered",
                "candidate": "bad_row",
                "parent_champion": "armD",
                "wall_minutes": 12.0,
                "compute_usd": 0.25,
                "confirmed_improvement": True,
                "paired_virgin_gate_passed": True,
                "holm_bonferroni_passed": True,
                "unassisted_official_wins": {
                    "Deity": {
                        "n_games": 12,
                        "official_non_time_wins": 4,
                        "official_time_wins": 0,
                        "unfinished_t360": 0,
                        "cp_leak": 2,
                    }
                },
            }
            lp.write_text(json.dumps(tampered_row) + "\n", encoding="utf-8")
            recs = ledger.load_ledger(lp, strict=False)
            summary = ledger.compute_ledger_summary(recs)
            self.assertEqual(summary["cumulative"]["confirmed_improvements"], 0)
            self.assertTrue(len(summary["integrity_warnings"]) == 1)

    def test_cli_record_and_summary_and_reject_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "cli_ledger.jsonl"
            md_path = Path(td) / "dashboard.md"

            wins_clean = json.dumps(
                {
                    "King": {
                        "n_games": 36,
                        "official_non_time_wins": 22,
                        "official_time_wins": 1,
                        "unfinished_t360": 0,
                        "cp_leak": 0,
                    }
                }
            )
            rc_ok = ledger.main(
                [
                    "record",
                    "--ledger",
                    str(lp),
                    "--wave-id",
                    "w_cli_1",
                    "--candidate",
                    "armD_v22",
                    "--parent-champion",
                    "armD_v21",
                    "--wall-minutes",
                    "18.0",
                    "--compute-usd",
                    "0.36",
                    "--confirmed-improvement",
                    "--paired-virgin-gate-passed",
                    "--holm-bonferroni-passed",
                    "--adjusted-p-value",
                    "0.01",
                    "--control-runs-reused",
                    "36",
                    "--wins-json",
                    wins_clean,
                    "--render-md",
                    str(md_path),
                ]
            )
            self.assertEqual(rc_ok, 0)
            self.assertTrue(md_path.is_file())
            self.assertIn("18.00 min", md_path.read_text(encoding="utf-8"))

            # CLI must reject cp_leak > 0 with non-zero exit code
            wins_leaky = json.dumps(
                {
                    "King": {
                        "n_games": 36,
                        "official_non_time_wins": 25,
                        "official_time_wins": 0,
                        "unfinished_t360": 0,
                        "cp_leak": 3,
                    }
                }
            )
            rc_bad = ledger.main(
                [
                    "record",
                    "--ledger",
                    str(lp),
                    "--wave-id",
                    "w_cli_bad",
                    "--candidate",
                    "leaky",
                    "--parent-champion",
                    "armD_v22",
                    "--wall-minutes",
                    "10.0",
                    "--compute-usd",
                    "0.20",
                    "--confirmed-improvement",
                    "--paired-virgin-gate-passed",
                    "--holm-bonferroni-passed",
                    "--wins-json",
                    wins_leaky,
                ]
            )
            self.assertEqual(rc_bad, 2)
            # Rejected record must NOT be appended
            self.assertEqual(len(ledger.load_ledger(lp)), 1)

            rc_sum = ledger.main(["summary", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_sum, 0)


class TestFcAsyncPipeline(unittest.TestCase):
    def test_overlapped_execution_achieves_speedup_gt_1_3x_and_respects_locks(self) -> None:
        # 4 candidates, each train=0.18s and eval=0.18s:
        # Sequential sum = 4 * 0.36s = 1.44s
        # Ideal 2-lane pipelined wall = 5 * 0.18s = 0.90s -> ~1.60x (> 1.3x easily!)
        stage_durations: Dict[Tuple[str, str], float] = {}
        jobs: List[pipe.CandidateJob] = []
        for idx in range(4):
            cname = f"cand_{idx + 1}"
            stage_durations[(cname, "train")] = 0.18
            stage_durations[(cname, "eval")] = 0.18
            jobs.append(
                pipe.CandidateJob(
                    name=cname,
                    train_cmd=["mock", "train", cname],
                    eval_cmd=["mock", "eval", cname],
                )
            )

        def mock_runner(
            job: pipe.CandidateJob,
            stage: str,
            cmd: pipe.CommandSpec,
            timeout_s: float | None,
        ) -> Tuple[int, str]:
            time.sleep(stage_durations[(job.name, stage)])
            return 0, ""

        cleanup_calls: List[str] = []
        report = pipe.run_async_pipeline(
            jobs,
            on_exit_callback=lambda: cleanup_calls.append("gpu_stopped"),
            runner=mock_runner,
        )

        self.assertTrue(report.ok)
        self.assertEqual(report.succeeded_candidates, ["cand_1", "cand_2", "cand_3", "cand_4"])
        self.assertEqual(report.failed_candidates, [])
        self.assertEqual(report.max_concurrent_gpu, 1)
        self.assertEqual(report.max_concurrent_cpu_fleet, 1)
        self.assertGreater(
            report.measured_pipeline_speedup,
            1.30,
            f"Expected >1.30x measured speedup, got {report.measured_pipeline_speedup:.3f}x "
            f"(seq={report.sequential_sum_s:.3f}s, wall={report.total_wall_s:.3f}s)",
        )
        self.assertGreater(report.overlap_s, 0.35)
        self.assertTrue(report.cleanup.ran)
        self.assertEqual(cleanup_calls, ["gpu_stopped"])

        # Verify strict causal ordering: eval(i) never starts before train(i) finishes
        by_key = {(s.candidate, s.stage): s for s in report.stages}
        for job in jobs:
            tr = by_key[(job.name, "train")]
            ev = by_key[(job.name, "eval")]
            self.assertGreaterEqual(ev.start_offset_s + 1e-4, tr.end_offset_s)

    def test_cleanup_hook_runs_unconditionally_on_stage_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "gpu_autostop_ran.txt"
            jobs = [
                pipe.CandidateJob(name="c1", train_cmd=["t1"], eval_cmd=["e1"]),
                pipe.CandidateJob(name="c2", train_cmd=["t2"], eval_cmd=["e2"]),
                pipe.CandidateJob(name="c3", train_cmd=["t3"], eval_cmd=["e3"]),
            ]

            def failing_runner(
                job: pipe.CandidateJob,
                stage: str,
                cmd: pipe.CommandSpec,
                timeout_s: float | None,
            ) -> Tuple[int, str]:
                time.sleep(0.04)
                if job.name == "c2" and stage == "train":
                    return 1, "CUDA OOM simulated"
                return 0, ""

            cb_fired: List[bool] = []
            cleanup_cmd = [
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(sentinel)!r}).write_text('stopped')",
            ]
            report = pipe.run_async_pipeline(
                jobs,
                on_exit_cmd=cleanup_cmd,
                on_exit_callback=lambda: cb_fired.append(True),
                fail_fast=True,
                runner=failing_runner,
            )

            self.assertFalse(report.ok)
            self.assertIn("c2", report.failed_candidates)
            # c2 failed train, so c2 eval must NOT have run
            c2_stages = [s.stage for s in report.stages if s.candidate == "c2"]
            self.assertEqual(c2_stages, ["train"])
            # Cleanup MUST have run unconditionally (both callback and shell command)
            self.assertEqual(cb_fired, [True])
            self.assertTrue(report.cleanup.ran)
            self.assertEqual(report.cleanup.returncode, 0)
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "stopped")

    def test_cli_mock_subprocesses_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep_json = Path(td) / "report.json"
            rep_md = Path(td) / "report.md"
            sentinel = Path(td) / "cli_cleanup.txt"

            # Dry-run succeeds immediately without executing stages or cleanup
            rc_dry = pipe.main(
                [
                    "--mock-candidates",
                    "3",
                    "--dry-run",
                    "--on-exit-cmd",
                    f"{sys.executable} -c \"open({str(sentinel)!r}, 'w').write('x')\"",
                    "--report-json",
                    str(rep_json),
                ]
            )
            self.assertEqual(rc_dry, 0)
            self.assertFalse(sentinel.exists())
            dry_data = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertTrue(dry_data["dry_run"])

            # Live mock subprocesses run overlapped (>1.3x) and execute cleanup command
            rc_live = pipe.main(
                [
                    "--mock-candidates",
                    "4",
                    "--mock-train-s",
                    "0.20",
                    "--mock-eval-s",
                    "0.20",
                    "--on-exit-cmd",
                    f"{sys.executable} -c \"from pathlib import Path; Path({str(sentinel)!r}).write_text('ok')\"",
                    "--report-json",
                    str(rep_json),
                    "--report-md",
                    str(rep_md),
                ]
            )
            self.assertEqual(rc_live, 0)
            self.assertTrue(sentinel.is_file())
            live_data = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertGreater(live_data["measured_pipeline_speedup"], 1.30)
            self.assertEqual(live_data["max_concurrent_gpu"], 1)
            self.assertEqual(live_data["max_concurrent_cpu_fleet"], 1)
            self.assertTrue(live_data["cleanup"]["ran"])
            self.assertTrue(rep_md.is_file())

    def test_manifest_load_and_continue_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path = Path(td) / "pipeline.json"
            sentinel = Path(td) / "manifest_cleanup.txt"
            py = sys.executable
            manifest_path.write_text(
                json.dumps(
                    {
                        "on_exit_cmd": [
                            py,
                            "-c",
                            f"from pathlib import Path; Path({str(sentinel)!r}).write_text('done')",
                        ],
                        "candidates": [
                            {
                                "name": "pretrained_eval_only",
                                "train_cmd": None,
                                "eval_cmd": [py, "-c", "import time; time.sleep(0.05)"],
                            },
                            {
                                "name": "failing_train",
                                "train_cmd": [py, "-c", "import sys; sys.exit(1)"],
                                "eval_cmd": [py, "-c", "print('should_not_run')"],
                            },
                            {
                                "name": "independent_winner",
                                "train_cmd": [py, "-c", "import time; time.sleep(0.05)"],
                                "eval_cmd": [py, "-c", "import time; time.sleep(0.05)"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            jobs, on_exit = pipe.load_pipeline_manifest(manifest_path)
            self.assertEqual(len(jobs), 3)
            report = pipe.run_async_pipeline(
                jobs,
                on_exit_cmd=on_exit,
                fail_fast=False,
            )
            self.assertFalse(report.ok)
            self.assertEqual(
                report.succeeded_candidates, ["pretrained_eval_only", "independent_winner"]
            )
            self.assertEqual(report.failed_candidates, ["failing_train"])
            self.assertTrue(report.cleanup.ran)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "done")


if __name__ == "__main__":
    unittest.main()
