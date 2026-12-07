#!/usr/bin/env python3
"""Unit tests for the Civ5 Research Lab Front-Door Telemetry CLI (`scripts/fc_lab_status.py` & `scripts/lab`)."""
from __future__ import annotations

import gzip
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_lab_ledger as lab_ledger  # noqa: E402
import fc_lab_status as lab  # noqa: E402
import fc_v21_vs_v22_funnel as fnl  # noqa: E402


def _write_synthetic_equal_db(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("CREATE TABLE Language_en_US (Tag TEXT, Text TEXT)")
        cur.execute("CREATE TABLE Units (ID INTEGER, Type TEXT, Description TEXT)")
        cur.execute("CREATE TABLE Buildings (ID INTEGER, Type TEXT, Description TEXT)")
        cur.execute("CREATE TABLE Projects (ID INTEGER, Type TEXT, Description TEXT)")
        cur.execute("CREATE TABLE Processes (ID INTEGER, Type TEXT, Description TEXT)")

        cur.executemany(
            "INSERT INTO Language_en_US VALUES (?, ?)",
            [
                ("TXT_KEY_BUILDING_LIBRARY", "Library"),
                ("TXT_KEY_BUILDING_UNIVERSITY", "University"),
                ("TXT_KEY_BUILDING_WALLS", "Walls"),
                ("TXT_KEY_UNIT_SS_BOOSTER", "SS Booster"),
                ("TXT_KEY_PROJECT_APOLLO_PROGRAM", "Apollo Program"),
            ],
        )
        cur.executemany(
            "INSERT INTO Buildings VALUES (?, ?, ?)",
            [
                (5, "BUILDING_LIBRARY", "TXT_KEY_BUILDING_LIBRARY"),
                (12, "BUILDING_UNIVERSITY", "TXT_KEY_BUILDING_UNIVERSITY"),
                (20, "BUILDING_WALLS", "TXT_KEY_BUILDING_WALLS"),
            ],
        )
        cur.executemany(
            "INSERT INTO Units VALUES (?, ?, ?)",
            [
                (85, "UNIT_SS_BOOSTER", "TXT_KEY_UNIT_SS_BOOSTER"),
                (31, "UNIT_COMPOSITE_BOWMAN", None),
            ],
        )
        cur.execute("INSERT INTO Projects VALUES (0, 'PROJECT_APOLLO_PROGRAM', 'TXT_KEY_PROJECT_APOLLO_PROGRAM')")
        cur.execute("INSERT INTO Processes VALUES (1, 'PROCESS_RESEARCH', NULL)")
        conn.commit()
    finally:
        conn.close()
    return db_path


def _write_synthetic_prod_fct1(
    path: Path,
    *,
    turn: int = 142,
    seat: int = 0,
    chosen_idx: int = 0,
    cands: List[Dict[str, Any]],
    compress_gz: bool = True,
) -> Path:
    fdtype = 1  # fp16
    f_dt = np.dtype("<f2")
    dw, dc = 24, 16
    chunks: List[bytes] = []
    chunks.append(fnl._FCT1_HDR.pack(fnl._FCT1_MAGIC, fnl._FCT1_VERSION, dw, dc, fdtype, 0))

    # Frame 1: World
    chunks.append(fnl._FCT1_FTYPE.pack(1))
    chunks.append(fnl._FCT1_WMETA.pack(1, turn, seat, 60, 40, 1, 1, 0, 0))
    type_id = np.zeros((64,), dtype=np.uint8)
    mask = np.zeros((64,), dtype=np.uint8)
    mask[0] = 1
    hex_qr = np.zeros((64, 2), dtype="<i2")
    rel_packed = np.zeros((1024,), dtype=np.uint8)
    w_active = np.zeros((1, dw), dtype=np.float32)
    w_active[0, 0] = float(turn) / 300.0
    chunks.extend([
        type_id.tobytes(),
        mask.tobytes(),
        hex_qr.tobytes(),
        rel_packed.tobytes(),
        w_active.astype(f_dt).tobytes(),
    ])

    # Frame 2: Decision in SUB_CITY_PRODUCTION (1)
    k = len(cands)
    chunks.append(fnl._FCT1_FTYPE.pack(2))
    chunks.append(
        fnl._FCT1_DMETA.pack(turn, seat, fnl.SUB_CITY_PRODUCTION, 0, 0, k, 1, 14, 9, chosen_idx, 0, -0.25, 0.72)
    )
    act_feat = np.zeros((16,), dtype=f_dt)
    c_verb = np.asarray([int(c["verb"]) for c in cands], dtype=np.uint8)
    c_pad1 = np.zeros((k,), dtype=np.int8)
    c_rel = np.zeros((k, 2), dtype="<i2")
    c_feat = np.zeros((k, dc), dtype=np.float32)
    for i, c in enumerate(cands):
        for fi, fv in c.get("feat", {}).items():
            c_feat[i, int(fi)] = float(fv)
    chunks.extend([
        act_feat.tobytes(),
        c_verb.tobytes(),
        c_pad1.tobytes(),
        c_rel.tobytes(),
        c_feat.astype(f_dt).tobytes(),
    ])

    blob = b"".join(chunks)
    if compress_gz:
        with gzip.open(path, "wb") as gz:
            gz.write(blob)
    else:
        path.write_bytes(blob)
    return path


class TestAgentsView(unittest.TestCase):
    def test_parent_subagent_tree_worktree_heartbeat_and_waiting_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain_dir = root / "brain"
            parent_id = "aaaaaaaa-1111-2222-3333-444444444444"
            child_active_id = "bbbbbbbb-1111-2222-3333-444444444444"
            child_done_id = "cccccccc-1111-2222-3333-444444444444"

            p_log = brain_dir / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
            c1_log = brain_dir / child_active_id / ".system_generated" / "logs" / "transcript.jsonl"
            c2_log = brain_dir / child_done_id / ".system_generated" / "logs" / "transcript.jsonl"
            for lp in (p_log, c1_log, c2_log):
                lp.parent.mkdir(parents=True, exist_ok=True)

            # Parent transcript invokes 2 subagents (using real Antigravity JSON-quoted arg encoding)
            parent_steps = [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:00:00Z",
                    "content": "<USER_REQUEST>\nRun Gate 0 v21 vs v22 telemetry validation\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:10:00Z",
                    "content": "Launching telemetry engineer and evaluator.",
                    "tool_calls": [
                        {
                            "name": "invoke_subagent",
                            "args": {
                                "Role": '"Gate 0 Fleet Runner"',
                                "Prompt": '"Monitor gate0_wave1 on civ5-controller"',
                                "TypeName": '"self"',
                            },
                        },
                        {
                            "name": "invoke_subagent",
                            "args": {
                                "Role": '"Ledger Auditor"',
                                "Prompt": '"Verify lab_velocity_ledger.jsonl"',
                                "TypeName": '"self"',
                            },
                        },
                    ],
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:10:02Z",
                    "content": f'Created the following subagent:\n{{"conversationId": "{child_active_id}"}}',
                },
                {
                    "step_index": 3,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:10:04Z",
                    "content": f'Created the following subagent:\n{{"conversationId": "{child_done_id}"}}',
                },
            ]
            p_log.write_text("\n".join(json.dumps(s) for s in parent_steps) + "\n", encoding="utf-8")

            # Active child running benchmark job in a specific worktree + referencing gate0_wave1 & VM
            c1_steps = [
                {
                    "step_index": 0,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:10:05Z",
                    "content": f"[Message] timestamp=2026-12-07T19:10:05Z sender={parent_id} content=Monitor gate0_wave1",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:29:30Z",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {
                                "CommandLine": '"cd /tmp/.worktrees/gate0-civ && ssh guido@34.63.209.11 tail -f runs/gate0_wave1.log"',
                                "toolSummary": '"Tail gate0_wave1 on civ5-controller"',
                            },
                        }
                    ],
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "RUNNING",
                    "created_at": "2026-12-07T19:29:35Z",
                    "content": "Command is running in the background (gate0_wave1.log); console.log ignored.",
                },
            ]
            c1_log.write_text("\n".join(json.dumps(s) for s in c1_steps) + "\n", encoding="utf-8")

            # Finished child that already sent send_message back to parent
            c2_steps = [
                {
                    "step_index": 0,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:10:06Z",
                    "content": f"[Message] timestamp=2026-12-07T19:10:06Z sender={parent_id} content=Audit ledger",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-12-07T19:20:00Z",
                    "tool_calls": [
                        {
                            "name": "send_message",
                            "args": {
                                "Recipient": f'"{parent_id}"',
                                "Message": '"Ledger verified: 0 cp_leak across all waves"',
                            },
                        }
                    ],
                },
            ]
            c2_log.write_text("\n".join(json.dumps(s) for s in c2_steps) + "\n", encoding="utf-8")

            # Sync file mtimes to synthetic timestamps so heartbeat ages are deterministic
            now_ts = lab._parse_iso_ts("2026-12-07T19:30:00Z")
            assert now_ts is not None
            os.utime(p_log, (now_ts - 1196, now_ts - 1196))
            os.utime(c1_log, (now_ts - 25, now_ts - 25))
            os.utime(c2_log, (now_ts - 600, now_ts - 600))

            fake_jobs = [
                {
                    "run_id": "gate0_wave1",
                    "status": "running",
                    "completed_unique": 42,
                    "target_games": 72,
                    "log_files": ["runs/gate0_wave1.log"],
                }
            ]
            with mock.patch.object(
                lab,
                "list_git_worktrees",
                return_value=[{"path": "/tmp/.worktrees/gate0-civ", "name": "gate0-civ", "branch": "gate0"}],
            ):
                view = lab.collect_agents_view(
                    brain_dir=brain_dir,
                    repo_root=root,
                    active_jobs=fake_jobs,
                    active_processes=[],
                    now_ts=now_ts,
                )

            self.assertEqual(view["n_agents"], 3)
            by_id = {a["agent_id"]: a for a in view["agents"]}

            # Parent is root with no self-parent and sees active child in waiting_on
            p_row = by_id[parent_id]
            self.assertEqual(p_row["parent_short"], "-")
            self.assertEqual(p_row["depth"], 0)
            self.assertIn("bbbbbbbb", p_row["waiting_on"])
            self.assertNotIn("cccccccc", p_row["waiting_on"])

            # Active child linked to parent, has exact role, worktree, heartbeat 25s, waiting_on job:gate0_wave1
            c1_row = by_id[child_active_id]
            self.assertEqual(c1_row["parent_id"], parent_id)
            self.assertEqual(c1_row["parent_short"], "aaaaaaaa")
            self.assertEqual(c1_row["depth"], 1)
            self.assertEqual(c1_row["role"], "Gate 0 Fleet Runner")
            self.assertEqual(c1_row["worktree"], "gate0-civ (gate0)")
            self.assertEqual(c1_row["heartbeat_age"], "25s")
            self.assertIn("job:gate0_wave1 (42/72)", c1_row["waiting_on"])
            self.assertNotIn("console.log", c1_row["waiting_on"])

            # Finished child marked done and not waiting
            c2_row = by_id[child_done_id]
            self.assertEqual(c2_row["parent_id"], parent_id)
            self.assertEqual(c2_row["status"], "done")
            self.assertEqual(c2_row["waiting_on"], "-")
            self.assertIn("Ledger verified", c2_row["last_concrete_output"])


class TestExperimentsAndLedgerView(unittest.TestCase):
    def test_gate0_binary_x_difficulty_dedup_outcome_separation_and_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            funnel_dir = runs_dir / "v21_vs_v22_funnel"
            (funnel_dir / "v21").mkdir(parents=True)
            (funnel_dir / "v22").mkdir(parents=True)

            # Plan manifest pins target_games = 72 and binary SHA256s
            (funnel_dir / "funnel_plan.json").write_text(
                json.dumps(
                    {
                        "run_id": "gate0_v21_vs_v22_20261207",
                        "target_games": 72,
                        "v21_binary_sha256": "a" * 64,
                        "v22_binary_sha256": "b" * 64,
                        "estimated_cost_usd": 0.085,
                    }
                ),
                encoding="utf-8",
            )

            # Gate 0 log with active worker, 1 retry, 1 timeout
            (runs_dir / "gate0_live.log").write_text(
                "\n".join(
                    [
                        "[fleet] civ5-rl-exp2 (us-east1-b, 1.2.3.4) ready in 22.1s",
                        "[fleet] civ5-rl-exp4 (us-east4-a, 1.2.3.5) ready in 25.0s",
                        "[fleet] civ5-rl-exp4 Spot stockout retry shard 2",
                        "[eval] seed 897409 timed out (rc=124)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # v21 eval games:
            # - King seed 1: Official Non-Time Win (SPACE)
            # - King seed 2: Official Time Win (TIME)
            # - King seed 3: Turn-Cap / Unfinished (official_ended=False) — MUST NOT count as official win!
            # - King seed 3 duplicate retry row (earlier failed timeout rc=124, then valid turn-cap)
            # - Deity seed 1: Rival Loss with cp_leak=0
            v21_rows = [
                {
                    "difficulty": "king",
                    "map": "Pangaea.lua",
                    "seed": 897401,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": True,
                    "victory_type": "SPACE",
                    "cp_leak": 0,
                    "elapsed_s": 120.0,
                },
                {
                    "difficulty": "king",
                    "map": "Continents.lua",
                    "seed": 897402,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": True,
                    "victory_type": "TIME",
                    "cp_leak": 0,
                    "elapsed_s": 140.0,
                },
                {
                    "difficulty": "king",
                    "map": "Archipelago.lua",
                    "seed": 897403,
                    "seat": 0,
                    "rc": 124,
                    "timeout": True,
                    "summary_valid": False,
                    "elapsed_s": 300.0,
                },
                {
                    "difficulty": "king",
                    "map": "Archipelago.lua",
                    "seed": 897403,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": False,
                    "official_win": False,
                    "victory_type": "NONE",
                    "cp_leak": 0,
                    "elapsed_s": 180.0,
                },
                {
                    "difficulty": "deity",
                    "map": "Pangaea.lua",
                    "seed": 897401,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": False,
                    "victory_type": "SPACE",
                    "cp_leak": 0,
                    "elapsed_s": 150.0,
                },
            ]
            (funnel_dir / "v21" / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in v21_rows) + "\n", encoding="utf-8"
            )

            # v22 eval games:
            # - King seed 1: Official Non-Time Win
            # - King seed 2: Official Non-Time Win
            # - Deity seed 1: Official Non-Time Win (zero leak!)
            # - Prince seed 1: Turn-Cap / Unfinished
            v22_rows = [
                {
                    "difficulty": "king",
                    "map": "Pangaea.lua",
                    "seed": 897401,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": True,
                    "victory_type": "SPACE",
                    "cp_leak": 0,
                    "elapsed_s": 115.0,
                },
                {
                    "difficulty": "king",
                    "map": "Continents.lua",
                    "seed": 897402,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": True,
                    "victory_type": "DOMINATION",
                    "cp_leak": 0,
                    "elapsed_s": 110.0,
                },
                {
                    "difficulty": "deity",
                    "map": "Pangaea.lua",
                    "seed": 897401,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": True,
                    "official_win": True,
                    "victory_type": "SPACE",
                    "cp_leak": 0,
                    "elapsed_s": 135.0,
                },
                {
                    "difficulty": "prince",
                    "map": "Pangaea.lua",
                    "seed": 897401,
                    "seat": 0,
                    "rc": 0,
                    "official_ended": False,
                    "official_win": False,
                    "victory_type": "NONE",
                    "cp_leak": 0,
                    "elapsed_s": 160.0,
                },
            ]
            (funnel_dir / "v22" / "eval_games.jsonl").write_text(
                "\n".join(json.dumps(r) for r in v22_rows) + "\n", encoding="utf-8"
            )

            # Counterfactual study cf_summary.json
            cf_dir = runs_dir / "cf_space_probe"
            cf_dir.mkdir(parents=True)
            (cf_dir / "cf_summary.json").write_text(
                json.dumps(
                    {
                        "experiment": "cf_space_probe",
                        "arms": {
                            "arm_d_v22": {"total_paired_branches": 24, "mean_delta_win_rate": 0.125, "cp_leak_total": 0},
                            "arm_ctrl": {"total_paired_branches": 24, "mean_delta_win_rate": 0.0, "cp_leak_total": 0},
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Wave ledger with 1 confirmed improvement wave
            ledger_path = runs_dir / "lab_velocity_ledger.jsonl"
            rec = lab_ledger.create_wave_record(
                wave_id="wave_01_v22_gate0",
                candidate="arm_d_v22",
                parent_champion="arm_d_v21",
                wall_minutes=18.5,
                compute_usd=0.085,
                confirmed_improvement=True,
                paired_virgin_gate_passed=True,
                holm_bonferroni_passed=True,
                adjusted_p_value=0.012,
                unassisted_official_wins={
                    "King": {"n_games": 18, "official_non_time_wins": 7, "official_time_wins": 2, "unfinished_t360": 3, "cp_leak": 0},
                    "Deity": {"n_games": 18, "official_non_time_wins": 2, "official_time_wins": 0, "unfinished_t360": 1, "cp_leak": 0},
                },
            )
            lab_ledger.append_wave_record(ledger_path, rec)

            # Cached GCP worker snapshot
            (runs_dir / ".gcp_instances_cache.json").write_text(
                json.dumps(
                    {
                        "source": "live",
                        "project": "reinforcenow",
                        "fetched_ts": time.time() - 30,
                        "running_count": 1,
                        "total_count": 2,
                        "estimated_hourly_usd": 0.58,
                        "instances": [
                            {
                                "name": "civ5-rl-exp2",
                                "zone": "us-east1-b",
                                "machine_type": "n2d-highcpu-128",
                                "provisioning": "SPOT",
                                "status": "RUNNING",
                                "nat_ip": "1.2.3.4",
                                "est_hourly_usd": 0.58,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            view = lab.collect_jobs_view(runs_dir=runs_dir, active_processes=[])
            self.assertEqual(view["n_jobs"], 1)
            job = view["jobs"][0]
            self.assertEqual(job["run_id"], "gate0_v21_vs_v22_20261207")
            self.assertEqual(job["completed_unique"], 8)  # 4 unique v21 + 4 unique v22 (duplicate seed 897403 deduped!)
            self.assertEqual(job["target_games"], 72)
            self.assertEqual(job["official_non_time_wins"], 4)  # 1 v21 King + 2 v22 King + 1 v22 Deity
            self.assertEqual(job["official_time_wins"], 1)      # 1 v21 King
            self.assertEqual(job["turn_cap_unfinished"], 2)     # 1 v21 King + 1 v22 Prince
            self.assertEqual(job["rival_losses"], 1)            # 1 v21 Deity
            self.assertEqual(job["cp_leak"], 0)
            self.assertEqual(job["retries"], 2)                 # 1 duplicate seed row + 1 log retry
            self.assertEqual(job["timeouts"], 2)                # 1 rc=124 row + 1 log timeout
            self.assertEqual(job["active_workers"], 2)
            self.assertAlmostEqual(job["estimated_cost_usd"], 0.085, places=4)

            bd_map = {(b["binary"], b["difficulty"]): b for b in job["breakdown"]}
            self.assertEqual(bd_map[("v21", "King")]["completed"], 3)
            self.assertEqual(bd_map[("v21", "King")]["official_non_time_wins"], 1)
            self.assertEqual(bd_map[("v21", "King")]["official_time_wins"], 1)
            self.assertEqual(bd_map[("v21", "King")]["turn_cap_unfinished"], 1)
            self.assertEqual(bd_map[("v22", "King")]["official_non_time_wins"], 2)
            self.assertEqual(bd_map[("v22", "Deity")]["official_non_time_wins"], 1)
            self.assertEqual(bd_map[("v22", "Prince")]["turn_cap_unfinished"], 1)

            # Verify CF study + Ledger + cached GCP
            self.assertEqual(len(view["cf_studies"]), 1)
            self.assertEqual(view["cf_studies"][0]["best_arm"], "arm_d_v22")
            self.assertEqual(view["ledger"]["confirmed_improvements"], 1)
            self.assertEqual(view["ledger"]["minutes_per_confirmed_improvement_display"], "18.50 min")
            self.assertEqual(view["ledger"]["usd_per_confirmed_improvement_display"], "$0.0850")
            self.assertEqual(view["ledger"]["king"]["official_non_time_wins"], 7)
            self.assertEqual(view["ledger"]["deity"]["official_non_time_wins"], 2)
            self.assertEqual(view["gcp"]["source"], "cache")
            self.assertEqual(view["gcp"]["running_count"], 1)


class TestInspectAndAcceptanceEmergency(unittest.TestCase):
    def test_acceptance_emergency_answers_all_4_questions_with_db_and_v21_compare(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = _write_synthetic_equal_db(root / "equal.db")
            v22_dir = root / "replay_v22"
            v21_dir = root / "replay_v21"
            v22_dir.mkdir()
            v21_dir.mkdir()

            # Synthetic v22 replay:
            # - audit.json with zero leak
            (v22_dir / "audit.json").write_text(
                json.dumps(
                    {
                        "neural_ownership_pct": 100.0,
                        "totals": {"orders_neural": 4512, "orders_cp_leak": 0, "unhandled_events": 0},
                        "turns": [
                            {"turn": 142, "decisions_offered": 19, "orders_neural": 19, "orders_cp_leak": 0, "orders_rejected": 1}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # - summary.csv with T142 snapshot
            (v22_dir / "summary.csv").write_text(
                "turn,player,cities,pop,sci,prod,gpt,happiness,score\n"
                "142,0,4,34,92,64,8,11,512\n",
                encoding="utf-8",
            )
            # - .fct1.gz at Turn 142 SUB_CITY_PRODUCTION
            _write_synthetic_prod_fct1(
                v22_dir / "trace_seat0.fct1.gz",
                turn=142,
                seat=0,
                chosen_idx=0,
                cands=[
                    {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {0: 0.72, 8: 1.0}},  # University
                    {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {0: 0.45, 9: 1.0}},  # Walls
                    {"verb": fnl.VERB_PROD_TRAIN, "feat": {0: 0.38, 9: 1.0}},      # Composite Bowman
                ],
                compress_gz=True,
            )
            # - override_trace.jsonl: prior T138 executed Library in city_id=8192, then T142 EmergencyInterruptFilter rejects University
            v22_traces = [
                {
                    "turn": 138,
                    "seat": 0,
                    "sub_id": 1,
                    "requested_verb": 5,
                    "requested_id": 5,  # BUILDING_LIBRARY
                    "executed": True,
                    "overridden_by": "",
                    "override_reason": "",
                    "state_delta": {"city_id": 8192, "order_type": 1},
                },
                {
                    "turn": 142,
                    "seat": 0,
                    "sub_id": 1,
                    "requested_verb": 5,
                    "requested_id": 12,  # BUILDING_UNIVERSITY
                    "executed": False,
                    "audit_accepted": False,
                    "overridden_by": "EmergencyInterruptFilter",
                    "override_reason": "non_mil_def_space_discarded",
                    "state_delta": {"city_id": 8192, "order_type": 1, "kept_existing_build": True},
                },
            ]
            (v22_dir / "override_trace.jsonl").write_text(
                "\n".join(json.dumps(r) for r in v22_traces) + "\n", encoding="utf-8"
            )

            # Matching v21 replay at exact same T142, seat=0, city_id=8192 (v21 silently accepted=true while discarding!)
            (v21_dir / "audit.json").write_text(
                json.dumps(
                    {
                        "neural_ownership_pct": 100.0,
                        "totals": {"orders_neural": 4490, "orders_cp_leak": 0, "unhandled_events": 0},
                    }
                ),
                encoding="utf-8",
            )
            _write_synthetic_prod_fct1(
                v21_dir / "trace_seat0.fct1.gz",
                turn=142,
                seat=0,
                chosen_idx=0,
                cands=[
                    {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {0: 0.72, 8: 1.0}},
                    {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {0: 0.45, 9: 1.0}},
                ],
                compress_gz=True,
            )
            v21_traces = [
                {
                    "turn": 138,
                    "seat": 0,
                    "sub_id": 1,
                    "requested_verb": 5,
                    "requested_id": 5,
                    "executed": True,
                    "overridden_by": "",
                    "override_reason": "",
                    "state_delta": {"city_id": 8192, "order_type": 1},
                },
                {
                    "turn": 142,
                    "seat": 0,
                    "sub_id": 1,
                    "requested_verb": 5,
                    "requested_id": 12,
                    "executed": False,
                    "audit_accepted": True,
                    "overridden_by": "EmergencyInterruptFilter",
                    "override_reason": "non_mil_def_discarded",
                    "state_delta": {"city_id": 8192, "order_type": 1, "kept_existing_build": True},
                },
            ]
            (v21_dir / "override_trace.jsonl").write_text(
                "\n".join(json.dumps(r) for r in v21_traces) + "\n", encoding="utf-8"
            )

            report = lab.inspect_game_turn(
                v22_dir,
                compare_path=v21_dir,
                db_path=db_path,
                acceptance_emergency=True,
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["turn"], 142)
            self.assertEqual(report["ownership"]["neural_orders"], 4512)
            self.assertEqual(report["ownership"]["cp_leak"], 0)
            self.assertEqual(report["ownership"]["ownership_pct"], 100.0)
            self.assertEqual(len(report["decisions"]), 1)
            self.assertEqual(report["decisions"][0]["shown_k"], 3)
            self.assertEqual(report["decisions"][0]["chosen"]["verb_name"], "PROD_CONSTRUCT")

            em = report["acceptance_emergency"]
            self.assertIsNotNone(em)
            # Q1: Arm D requested University (BUILDING_UNIVERSITY, id=12) via PROD_CONSTRUCT
            q1 = em["q1_arm_d_request"]
            self.assertEqual(q1["requested_verb"], 5)
            self.assertEqual(q1["requested_verb_name"], "PROD_CONSTRUCT")
            self.assertEqual(q1["order_type_name"], "ORDER_CONSTRUCT")
            self.assertTrue(q1["item"]["resolved"])
            self.assertEqual(q1["item"]["name"], "University")
            self.assertEqual(q1["item"]["type"], "BUILDING_UNIVERSITY")

            # Q2: City queue before (Library from T138) and after (unchanged; kept_existing_build=true)
            q2 = em["q2_city_queue_before_after"]
            self.assertEqual(q2["city_id"], 8192)
            self.assertTrue(q2["kept_existing_build"])
            self.assertIn("Library", q2["queue_before"])
            self.assertIn("BUILDING_LIBRARY", q2["queue_before"])
            self.assertIn("kept_existing_build=true", q2["queue_after"])
            self.assertIn("Library", q2["queue_after"])

            # Q3: Engine rejected/discarded & why
            q3 = em["q3_engine_action_and_why"]
            self.assertFalse(q3["executed"])
            self.assertEqual(q3["overridden_by"], "EmergencyInterruptFilter")
            self.assertEqual(q3["override_reason"], "non_mil_def_space_discarded")
            self.assertIn("REJECTED", q3["verdict"])

            # Q4: Matching v21 replay comparison
            q4 = em["q4_v21_comparison"]
            self.assertIsNotNone(q4)
            self.assertEqual(q4["turn"], 142)
            self.assertEqual(q4["city_id"], 8192)
            self.assertEqual(q4["requested_item"]["name"], "University")
            self.assertTrue(q4["audit_accepted"])
            self.assertEqual(q4["override_reason"], "non_mil_def_discarded")

            # Rendered text includes all 4 numbered acceptance answers and v21 comparison table
            rendered = lab.render_inspect_view(report, ansi=lab._Ansi(False))
            self.assertIn("1. Arm D Request:", rendered)
            self.assertIn("University (BUILDING_UNIVERSITY, id=12)", rendered)
            self.assertIn("2. City Queue (city_id=8192):", rendered)
            self.assertIn("3. Engine Action & Why:", rendered)
            self.assertIn("4. Matching v21 Comparison", rendered)
            self.assertIn("Compare (v21)", rendered)

            # Fallback without equal.db produces clean ID fallback ("Building #12")
            no_db_report = lab.inspect_game_turn(v22_dir, db_path=None, acceptance_emergency=True)
            self.assertEqual(no_db_report["acceptance_emergency"]["q1_arm_d_request"]["item"]["display"], "Building #12")


class TestCliExitCodesAndRemote(unittest.TestCase):
    def test_cli_once_json_exit_codes_and_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            brain_dir = root / "brain"
            runs_dir.mkdir()
            brain_dir.mkdir()

            # status --once --json -> exit 0 + valid JSON
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lab.main(
                    [
                        "status",
                        "--once",
                        "--json",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--runs-dir",
                        str(runs_dir),
                        "--brain-dir",
                        str(brain_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertIn("meta", payload)
            self.assertIn("agents", payload)
            self.assertIn("jobs", payload)

            # agents --once --json -> exit 0 + only agents view
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = lab.main(
                    [
                        "agents",
                        "--once",
                        "--json",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--runs-dir",
                        str(runs_dir),
                        "--brain-dir",
                        str(brain_dir),
                    ]
                )
            self.assertEqual(rc2, 0)
            p2 = json.loads(buf2.getvalue())
            self.assertIn("agents", p2)
            self.assertNotIn("jobs", p2)

            # inspect on nonexistent path -> exit 2
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = lab.main(["inspect", "--game", str(root / "does_not_exist"), "--json"])
            self.assertEqual(rc3, 2)
            self.assertFalse(json.loads(buf3.getvalue())["ok"])

            # inspect --acceptance-emergency with no EmergencyInterruptFilter event -> exit 1
            empty_game = root / "empty_game"
            empty_game.mkdir()
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc4 = lab.main(["inspect", "--game", str(empty_game), "--acceptance-emergency", "--json"])
            self.assertEqual(rc4, 1)
            self.assertFalse(json.loads(buf4.getvalue())["ok"])

            # Executable wrapper scripts/lab runs cleanly end-to-end
            wrapper = SCRIPTS_DIR / "lab"
            self.assertTrue(wrapper.is_file())
            self.assertTrue(os.access(wrapper, os.X_OK))
            proc = subprocess.run(
                [
                    str(wrapper),
                    "jobs",
                    "--once",
                    "--json",
                    "--runs-dir",
                    str(runs_dir),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            w_json = json.loads(proc.stdout)
            self.assertIn("jobs", w_json)

    def test_remote_mode_ssh_roundtrip(self) -> None:
        fake_remote_snap = {
            "meta": {"host": "civ5-controller", "commit": "ec26d49", "branch": "main", "timestamp_utc": "2026-12-07T19:30:00Z"},
            "agents": {"brain_dir": "/home/guido/.gemini/antigravity-cli/brain", "n_agents": 0, "n_active": 0, "agents": [], "worktrees": [], "active_processes": []},
            "jobs": {
                "runs_dir": "/home/guido/civ/runs",
                "n_jobs": 0,
                "jobs": [],
                "cf_studies": [],
                "ledger": {"n_waves": 0, "confirmed_improvements": 0, "total_cp_leak": 0, "king": {}, "deity": {}},
                "gcp": {"source": "disabled"},
            },
        }
        fake_proc = subprocess.CompletedProcess(
            args=["ssh"],
            returncode=0,
            stdout=json.dumps(fake_remote_snap),
            stderr="",
        )
        with mock.patch("subprocess.run", return_value=fake_proc) as mock_run:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lab.main(
                    [
                        "status",
                        "--once",
                        "--json",
                        "--remote",
                        "guido@34.63.209.11",
                        "--ssh-key",
                        "~/.ssh/civ5_gcp_ed25519",
                    ]
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["remote_source"], "guido@34.63.209.11")
            self.assertEqual(out["meta"]["host"], "civ5-controller")
            called_cmd = mock_run.call_args[0][0]
            self.assertEqual(called_cmd[0], "ssh")
            self.assertIn("guido@34.63.209.11", called_cmd)
            self.assertIn("--once --json", called_cmd[-1])


if __name__ == "__main__":
    unittest.main()
