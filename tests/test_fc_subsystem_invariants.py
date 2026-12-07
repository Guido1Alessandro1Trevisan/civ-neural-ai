"""Unit tests for `scripts/fc_subsystem_audit.py` across all 8 critical Full-Control
subsystems and cross-subsystem neural override integrity.

Run:
  PYTHONPATH=src .venv/bin/python3 -m unittest tests/test_fc_subsystem_invariants.py -v
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_subsystem_audit as audit  # noqa: E402
from civ_ai.civ5.training.fct1_stream_reader import (  # noqa: E402
    CPP_FCT1_DTYPE_FP32,
    CPP_FCT1_MAGIC,
    CPP_FCT1_VERSION,
    FCT1_FRAME_DECISION,
    FCT1_FRAME_WORLD,
    _DEC_META_STRUCT,
    _FRAME_TYPE_STRUCT,
    _HEADER_STRUCT,
    _WORLD_META_STRUCT,
)


def _make_row(
    sub_id: int,
    cands: List[Tuple[int, Dict[int, float]]],
    chosen_idx: int,
    *,
    emp_era: float = 4.0,
    korea_trait: bool = False,
    turn: int = 120,
    k_max: int = 8,
) -> Dict[str, Any]:
    cf = np.zeros((k_max, 16), dtype=np.float32)
    cv = np.zeros((k_max,), dtype=np.int64)
    cm = np.zeros((k_max,), dtype=np.bool_)
    for k, (verb, feats) in enumerate(cands):
        cm[k] = True
        cv[k] = verb
        for fidx, fval in feats.items():
            cf[k, fidx] = float(fval)
    wf = np.zeros((64, 24), dtype=np.float32)
    wf[0, 0] = float(turn) / 300.0
    wf[0, 1] = float(emp_era) / 7.0
    if korea_trait:
        wf[audit.WORLD_SLOT_CIV_TRAIT, audit.CIV_TRAIT_SPEC_SCI_IDX] = 1.0
    return {
        "sub_id": sub_id,
        "cand_feat": cf,
        "cand_verb": cv,
        "cand_mask": cm,
        "chosen_idx": chosen_idx,
        "world_feat": wf,
        "turn": turn,
    }


def _pack_rows(rows: List[Dict[str, Any]], k_max: int = 8) -> audit.DecisionBank:
    if not rows:
        return audit.DecisionBank.empty()
    return audit.DecisionBank(
        sub_id=np.asarray([r["sub_id"] for r in rows], dtype=np.int64),
        cand_feat=np.stack([r["cand_feat"] for r in rows], axis=0),
        cand_verb=np.stack([r["cand_verb"] for r in rows], axis=0),
        cand_mask=np.stack([r["cand_mask"] for r in rows], axis=0),
        chosen_idx=np.asarray([r["chosen_idx"] for r in rows], dtype=np.int64),
        world_feat=np.stack([r["world_feat"] for r in rows], axis=0),
        turn=np.asarray([r["turn"] for r in rows], dtype=np.int64),
    )


def _build_healthy_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # 1. SUB_CITY_CITIZENS: 10 open-slot decisions (5 Korea, 5 ordinary), 80% staff scientists
    for i in range(10):
        pick = 1 if i < 8 else 0
        rows.append(
            _make_row(
                audit.SUB_CITY_CITIZENS,
                [
                    (8, {5: 0.5, 13: 0.0}),   # FOCUS_DEFAULT
                    (8, {5: 0.5, 13: 1.0}),   # FOCUS_STAFF_SCIENTISTS
                ],
                chosen_idx=pick,
                korea_trait=(i < 5),
            )
        )

    # 2. SUB_TRADE_ROUTE: 10 decisions with active + relocate legal, 90% active route
    for i in range(10):
        rows.append(
            _make_row(
                audit.SUB_TRADE_ROUTE,
                [
                    (33, {6: 1.0, 10: 1.0, 13: 0.0}),  # TR_INT_FOOD
                    (32, {8: 0.8, 9: 0.5, 13: 0.0}),   # TR_EXT_MAJOR
                    (35, {10: 1.0, 13: 1.0}),          # TR_RELOCATE
                ],
                chosen_idx=(2 if i == 9 else 0),
            )
        )

    # 3. SUB_DIPLOMACY_PROACTIVE: 10 decisions, 50% wait, 50% coop/luxury/RA
    for i in range(10):
        rows.append(
            _make_row(
                audit.SUB_DIPLOMACY_PROACTIVE,
                [
                    (48, {}),  # DIPLO_WAIT
                    (51, {}),  # DIPLO_PROPOSE_LUXURY_SWAP / DOF / RA
                ],
                chosen_idx=(1 if i < 5 else 0),
            )
        )

    # 4. SUB_CITY_PRODUCTION: 10 decisions with Apollo/SS part legal, 80% Space pick
    for i in range(10):
        rows.append(
            _make_row(
                audit.SUB_CITY_PRODUCTION,
                [
                    (5, {12: 0.0}),  # regular building
                    (6, {12: 1.0}),  # PROJECT_APOLLO_PROGRAM / SS
                    (7, {12: 0.0}),  # PROCESS_WEALTH
                ],
                chosen_idx=(1 if i < 8 else 0),
            )
        )

    # 5. SUB_RESEARCH: 10 decisions, on-era science & space techs chosen
    for i in range(10):
        rows.append(
            _make_row(
                audit.SUB_RESEARCH,
                [
                    (0, {8: 2.0 / 7.0, 9: 0.0, 13: 0.0}),  # lagging tech
                    (0, {8: 4.0 / 7.0, 9: 1.0, 13: 1.0}),  # current-era space/sci tech
                ],
                chosen_idx=1,
                emp_era=4.0,
            )
        )

    # 6. SUB_SETTLER_WORKER: 10 decisions, 90% work/found or move, 10% wait
    for i in range(10):
        rows.append(
            _make_row(
                audit.SUB_SETTLER_WORKER,
                [
                    (36, {}),  # WORKER_BUILD_HERE / SETTLER_FOUND
                    (37, {}),  # MOVE
                    (39, {}),  # WAIT
                ],
                chosen_idx=(2 if i == 9 else 0),
            )
        )

    # 7. SUB_UNIT_ORDER (12 decisions, 75% attack/move) & SUB_CITY_COMBAT (6 fire, properly labeled verb 18)
    for i in range(12):
        rows.append(
            _make_row(
                audit.SUB_UNIT_ORDER,
                [
                    (44, {}),  # ACT_RANGE_ATTACK
                    (60, {}),  # ACT_MOVE
                    (63, {}),  # ACT_SKIP
                ],
                chosen_idx=(0 if i < 8 else (1 if i < 11 else 2)),
            )
        )
    for _ in range(6):
        rows.append(
            _make_row(
                audit.SUB_CITY_COMBAT,
                [
                    (18, {8: 1.0, 11: 0.0}),  # lethal kill properly tagged verb 18
                    (17, {8: 0.0, 11: 0.0}),  # standard bombard
                ],
                chosen_idx=0,
            )
        )

    # 8. SUB_GREAT_PEOPLE: 6 actionable decisions, 5 used (bulb/academy), 1 skipped
    for i in range(6):
        rows.append(
            _make_row(
                audit.SUB_GREAT_PEOPLE,
                [
                    (59, {}),  # GP_DISCOVER / active ability
                    (56, {}),  # GP_SKIP
                ],
                chosen_idx=(1 if i == 5 else 0),
            )
        )

    return rows


def _build_healthy_eval_games() -> List[Dict[str, Any]]:
    return [
        {
            "seed": 890001 + i,
            "rc": 0,
            "cp_leak": 0,
            "unhandled": 0,
            "t100_cities": 4,
            "t100_workers": 4,
            "t200_sci": 210,
            "rocketry_turn": 225,
            "apollo_offered": 4,
            "apollo_picked": 1,
            "ss_parts_offered": 12,
            "ss_parts_picked": 6,
            "ss_parts_added": 6,
        }
        for i in range(4)
    ]


def _write_minimal_fct1(path: Path, decisions: List[Dict[str, Any]]) -> None:
    """Write a byte-exact C++ FCT1 v1 binary stream readable by `read_cpp_fct1_stream`."""
    with open(path, "wb") as fp:
        fp.write(_HEADER_STRUCT.pack(CPP_FCT1_MAGIC, CPP_FCT1_VERSION, 24, 16, CPP_FCT1_DTYPE_FP32, 0))
        # Write 1 world frame (epoch 1) with Korea trait in Slot 57
        fp.write(_FRAME_TYPE_STRUCT.pack(FCT1_FRAME_WORLD))
        active_indices = [0, 57]
        fp.write(_WORLD_META_STRUCT.pack(1, 120, 0, 66, 42, 1, len(active_indices), 0, 0))
        type_ids = np.zeros((64,), dtype=np.uint8)
        type_ids[0] = 0
        type_ids[57] = 7
        mask = np.zeros((64,), dtype=np.uint8)
        mask[0] = 1
        mask[57] = 1
        hex_qr = np.full((64, 2), -1, dtype=np.int16)
        rel_packed = np.zeros((1024,), dtype=np.uint8)
        fp.write(type_ids.tobytes())
        fp.write(mask.tobytes())
        fp.write(hex_qr.tobytes())
        fp.write(rel_packed.tobytes())
        for idx in active_indices:
            feat = np.zeros((24,), dtype=np.float32)
            if idx == 0:
                feat[0] = 120.0 / 300.0
                feat[1] = 4.0 / 7.0
            elif idx == 57:
                feat[audit.CIV_TRAIT_SPEC_SCI_IDX] = 1.0
            fp.write(feat.tobytes())

        for r in decisions:
            k = int(r["cand_mask"].sum())
            fp.write(_FRAME_TYPE_STRUCT.pack(FCT1_FRAME_DECISION))
            fp.write(
                _DEC_META_STRUCT.pack(
                    int(r["turn"]),
                    0,
                    int(r["sub_id"]),
                    0,
                    1,
                    k,
                    1,
                    -1,
                    -1,
                    int(r["chosen_idx"]),
                    0,
                    -0.1,
                    0.5,
                )
            )
            fp.write(np.zeros((16,), dtype=np.float32).tobytes())
            fp.write(r["cand_verb"][:k].astype(np.uint8).tobytes())
            fp.write(np.full((k,), -1, dtype=np.int8).tobytes())
            fp.write(np.zeros((k, 2), dtype=np.int16).tobytes())
            fp.write(r["cand_feat"][:k].astype(np.float32).tobytes())


class TestFCSubsystemInvariants(unittest.TestCase):
    def test_healthy_suite_all_pass(self) -> None:
        bank = _pack_rows(_build_healthy_rows())
        clean_traces = [
            {
                "turn": 120,
                "seat": 0,
                "sub_id": audit.SUB_CITY_CITIZENS,
                "requested_verb": 8,
                "requested_id": 99,
                "executed": True,
                "overridden_by": "",
                "override_reason": "",
                "state_delta": {"sci_worked": 2},
            }
        ]
        rep = audit.run_subsystem_audit(
            bank=bank,
            eval_games=_build_healthy_eval_games(),
            override_traces=clean_traces,
        )
        self.assertEqual(rep["overall_status"], "PASS", msg=audit.render_markdown_report(rep))
        self.assertEqual(rep["totals"]["n_fail"], 0)
        self.assertEqual(rep["totals"]["n_warn"], 0)
        self.assertEqual(rep["totals"]["n_pass"], 9)

    def test_korea_specialist_stripped_fails(self) -> None:
        # Case A: Fix D override trace explicitly strips Korea specialist
        fixd_trace = [
            {
                "turn": 140,
                "seat": 0,
                "sub_id": audit.SUB_CITY_CITIZENS,
                "requested_verb": 8,
                "requested_id": 99,
                "executed": True,
                "overridden_by": "FixD_StarvationGuard",
                "override_reason": "netFoodX100=-400_double_sub",
                "state_delta": {"tot_specs_before": 3, "tot_specs_after": 0},
            }
        ]
        rep = audit.run_subsystem_audit(override_traces=fixd_trace)
        self.assertEqual(rep["checks_by_name"]["SUB_CITY_CITIZENS"]["status"], "FAIL")
        self.assertEqual(rep["checks_by_name"]["NEURAL_OVERRIDE_INTEGRITY"]["status"], "FAIL")
        self.assertGreater(
            rep["checks_by_name"]["NEURAL_OVERRIDE_INTEGRITY"]["metrics"]["legacy_override_count"], 0
        )

        # Case B: Probe 1 Korea food-secure city has tot_specs=0 despite open slots
        p1_rows = [
            {
                "type": "probe1_trace",
                "turn": 140 + i,
                "civ": "CIVILIZATION_KOREA",
                "sci_slots": 2,
                "all_slots": 4,
                "sci_worked": 0,
                "tot_specs": 0,
                "net_food_pre": 600,
                "probe_forced_action": "none",
            }
            for i in range(4)
        ]
        rep_p1 = audit.run_subsystem_audit(probe1_traces=p1_rows)
        self.assertEqual(rep_p1["checks_by_name"]["SUB_CITY_CITIZENS"]["status"], "FAIL")

        # Case C: Decision bank shows Korea picking 0% open specialist slots
        kr_rows = [
            _make_row(
                audit.SUB_CITY_CITIZENS,
                [(8, {5: 0.5, 13: 0.0}), (8, {5: 0.5, 13: 1.0})],
                chosen_idx=0,
                korea_trait=True,
            )
            for _ in range(5)
        ]
        rep_kr = audit.run_subsystem_audit(bank=_pack_rows(kr_rows))
        self.assertEqual(rep_kr["checks_by_name"]["SUB_CITY_CITIZENS"]["status"], "FAIL")

    def test_trade_route_80pct_relocate_pingpong_fails(self) -> None:
        # 8/10 = 80% TR_RELOCATE when active route is legal -> FAIL
        tr_rows = [
            _make_row(
                audit.SUB_TRADE_ROUTE,
                [
                    (33, {6: 1.0, 10: 1.0, 13: 0.0}),
                    (35, {10: 1.0, 13: 1.0}),
                ],
                chosen_idx=(1 if i < 8 else 0),
            )
            for i in range(10)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(tr_rows))
        c = rep["checks_by_name"]["SUB_TRADE_ROUTE"]
        self.assertEqual(c["status"], "FAIL")
        self.assertAlmostEqual(c["metrics"]["reloc_pingpong_rate"], 0.80, places=4)

        # 3/10 = 30% TR_RELOCATE -> WARN
        tr_warn = [
            _make_row(
                audit.SUB_TRADE_ROUTE,
                [(33, {6: 1.0, 13: 0.0}), (35, {13: 1.0})],
                chosen_idx=(1 if i < 3 else 0),
            )
            for i in range(10)
        ]
        rep_w = audit.run_subsystem_audit(bank=_pack_rows(tr_warn))
        self.assertEqual(rep_w["checks_by_name"]["SUB_TRADE_ROUTE"]["status"], "WARN")

    def test_diplomacy_95pct_wait_and_int_max_kills_fail(self) -> None:
        # 19/20 = 95% DIPLO_WAIT -> FAIL
        dip_rows = [
            _make_row(
                audit.SUB_DIPLOMACY_PROACTIVE,
                [(48, {}), (51, {})],
                chosen_idx=(0 if i < 19 else 1),
            )
            for i in range(20)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(dip_rows))
        c = rep["checks_by_name"]["SUB_DIPLOMACY_PROACTIVE"]
        self.assertEqual(c["status"], "FAIL")
        self.assertAlmostEqual(c["metrics"]["wait_or_reject_rate"], 0.95, places=4)

        # Probe 2 funnel with GetDealValue == INT_MAX -> FAIL
        p2_rows = [
            {
                "type": "probe2_funnel",
                "turn": 110,
                "legal": 1,
                "drop_reason": "rival_rejected_all_tiers",
                "valGpt7": audit.INT_MAX_SENTINEL,
            }
        ]
        rep_p2 = audit.run_subsystem_audit(probe2_funnels=p2_rows)
        self.assertEqual(rep_p2["checks_by_name"]["SUB_DIPLOMACY_PROACTIVE"]["status"], "FAIL")
        self.assertEqual(rep_p2["checks_by_name"]["SUB_DIPLOMACY_PROACTIVE"]["metrics"]["int_max_kills"], 1)

    def test_production_zero_space_pick_fails(self) -> None:
        # 0/6 Space pick in decision bank -> FAIL
        prod_rows = [
            _make_row(
                audit.SUB_CITY_PRODUCTION,
                [(5, {12: 0.0}), (4, {12: 1.0})],
                chosen_idx=0,
            )
            for _ in range(6)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(prod_rows))
        c = rep["checks_by_name"]["SUB_CITY_PRODUCTION"]
        self.assertEqual(c["status"], "FAIL")
        self.assertEqual(c["metrics"]["space_pick_rate"], 0.0)
        self.assertEqual(c["metrics"]["space_ignore_rate"], 1.0)

        # eval_games.jsonl with 2/1000 SS parts -> FAIL
        eg = [{"seed": 1, "rc": 0, "cp_leak": 0, "apollo_offered": 10, "apollo_picked": 2, "ss_parts_offered": 1000, "ss_parts_picked": 2}]
        rep_eg = audit.run_subsystem_audit(eval_games=eg)
        self.assertEqual(rep_eg["checks_by_name"]["SUB_CITY_PRODUCTION"]["status"], "FAIL")

    def test_research_era_lag_and_space_tech_ignore_fail(self) -> None:
        # 6/10 picks 3 eras behind empire era + 0% spaceship tech -> FAIL
        res_rows = [
            _make_row(
                audit.SUB_RESEARCH,
                [
                    (0, {8: 2.0 / 7.0, 9: 0.0, 13: 0.0}),
                    (0, {8: 5.0 / 7.0, 9: 1.0, 13: 1.0}),
                ],
                chosen_idx=0,
                emp_era=5.0,
            )
            for _ in range(6)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(res_rows))
        c = rep["checks_by_name"]["SUB_RESEARCH"]
        self.assertEqual(c["status"], "FAIL")
        self.assertGreaterEqual(c["metrics"]["deep_era_lag_rate"], 0.99)

    def test_settler_worker_high_wait_fails(self) -> None:
        sw_rows = [
            _make_row(
                audit.SUB_SETTLER_WORKER,
                [(36, {}), (37, {}), (39, {})],
                chosen_idx=(2 if i < 7 else 0),
            )
            for i in range(10)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(sw_rows))
        self.assertEqual(rep["checks_by_name"]["SUB_SETTLER_WORKER"]["status"], "FAIL")

    def test_unit_skip_and_city_combat_verb18_bug(self) -> None:
        # High unit skip (60%) -> FAIL; city combat feat[8]=1 with verb=17 -> detects verb18 bug
        u_rows = [
            _make_row(
                audit.SUB_UNIT_ORDER,
                [(44, {}), (60, {}), (63, {})],
                chosen_idx=(2 if i < 6 else 1),
            )
            for i in range(10)
        ]
        c_rows = [
            _make_row(
                audit.SUB_CITY_COMBAT,
                [(17, {8: 1.0, 11: 0.0})],  # isKill=1 mislabeled verb 17
                chosen_idx=0,
            )
            for _ in range(5)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(u_rows + c_rows))
        c = rep["checks_by_name"]["SUB_UNIT_ORDER / SUB_CITY_COMBAT"]
        self.assertEqual(c["status"], "FAIL")
        self.assertEqual(c["metrics"]["city_verb18_mislabeled_kills"], 5)

        # City combat bug alone -> WARN
        rep_c = audit.run_subsystem_audit(bank=_pack_rows(c_rows))
        self.assertEqual(rep_c["checks_by_name"]["SUB_UNIT_ORDER / SUB_CITY_COMBAT"]["status"], "WARN")

    def test_great_people_high_skip_fails(self) -> None:
        gp_rows = [
            _make_row(audit.SUB_GREAT_PEOPLE, [(59, {}), (56, {})], chosen_idx=1)
            for _ in range(5)
        ]
        rep = audit.run_subsystem_audit(bank=_pack_rows(gp_rows))
        self.assertEqual(rep["checks_by_name"]["SUB_GREAT_PEOPLE"]["status"], "FAIL")

    def test_legacy_override_and_cp_leak_fail(self) -> None:
        traces = [
            {
                "turn": 95,
                "seat": 0,
                "sub_id": audit.SUB_CITY_PRODUCTION,
                "requested_verb": 6,
                "requested_id": 12,
                "executed": False,
                "overridden_by": "EmergencyInterruptFilter",
                "override_reason": "non_mil_def_discarded",
                "state_delta": {},
            }
        ]
        eg = [{"seed": 1, "rc": 0, "cp_leak": 2, "unhandled": 0}]
        rep = audit.run_subsystem_audit(override_traces=traces, eval_games=eg)
        ov = rep["checks_by_name"]["NEURAL_OVERRIDE_INTEGRITY"]
        self.assertEqual(ov["status"], "FAIL")
        self.assertEqual(ov["metrics"]["legacy_override_count"], 3)
        self.assertEqual(ov["metrics"]["cp_leak_total"], 2)
        self.assertTrue(len(ov["metrics"]["top_override_reasons"]) >= 2)

    def test_cli_end_to_end_npz_fct1_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            healthy = _build_healthy_rows()
            bank = _pack_rows(healthy)

            npz_path = td / "forgetting_probe_test.npz"
            np.savez(
                npz_path,
                sub_id=bank.sub_id,
                cand_feat=bank.cand_feat,
                cand_verb=bank.cand_verb,
                cand_mask=bank.cand_mask,
                chosen_idx=bank.chosen_idx,
                world_feat=bank.world_feat,
                turn=bank.turn,
            )

            fct1_path = td / "sample_stream.fct1"
            _write_minimal_fct1(fct1_path, healthy[:12])

            eval_path = td / "eval_games.jsonl"
            eval_path.write_text(
                "\n".join(json.dumps(r) for r in _build_healthy_eval_games()) + "\n",
                encoding="utf-8",
            )

            json_out = td / "audit_report.json"
            md_out = td / "audit_report.md"

            rc = audit.main(
                [
                    "--npz",
                    str(npz_path),
                    "--fct1",
                    str(fct1_path),
                    "--eval-jsonl",
                    str(eval_path),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                    "--fail-on-error",
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["overall_status"], "PASS")
            self.assertEqual(payload["totals"]["bank_decisions"], bank.size + 12)
            self.assertIn("SUB_CITY_CITIZENS", md_out.read_text(encoding="utf-8"))

            # Now inject a legacy override trace and confirm --fail-on-error exits 2
            bad_trace = td / "overrides.jsonl"
            bad_trace.write_text(
                json.dumps(
                    {
                        "turn": 150,
                        "seat": 0,
                        "sub_id": audit.SUB_DIPLOMACY_PROACTIVE,
                        "requested_verb": 51,
                        "requested_id": 3,
                        "executed": False,
                        "overridden_by": "RivalDealAI_Sentinel",
                        "override_reason": "GetDealValue_INT_MAX",
                        "state_delta": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc_fail = audit.main(
                [
                    str(npz_path),
                    str(bad_trace),
                    "--fail-on-error",
                ]
            )
            self.assertEqual(rc_fail, 2)


if __name__ == "__main__":
    unittest.main()
