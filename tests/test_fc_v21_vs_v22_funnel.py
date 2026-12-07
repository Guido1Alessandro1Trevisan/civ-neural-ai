#!/usr/bin/env python3
"""Unit tests for Frozen Arm D v21 vs v22 4-Stage Action Funnel & Paired Turn-0 Validator."""
from __future__ import annotations

import gzip
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_cf_engine as cfe  # noqa: E402
import fc_v21_vs_v22_funnel as fnl  # noqa: E402


def _make_npz(
    path: Path,
    rows: List[Dict[str, Any]],
    *,
    k_width: int = 16,
    with_world_feat: bool = True,
    with_raw_k: bool = False,
) -> Path:
    n = len(rows)
    sub_id = np.zeros((n,), dtype=np.int64)
    cand_feat = np.zeros((n, k_width, 16), dtype=np.float32)
    cand_verb = np.zeros((n, k_width), dtype=np.int64)
    cand_mask = np.zeros((n, k_width), dtype=np.bool_)
    chosen_idx = np.zeros((n,), dtype=np.int64)
    world_feat = np.zeros((n, 64, 24), dtype=np.float32)
    turn = np.zeros((n,), dtype=np.int64)
    raw_k = np.zeros((n,), dtype=np.int64)

    for i, r in enumerate(rows):
        sub_id[i] = int(r["sub_id"])
        turn[i] = int(r.get("turn", 100 + i))
        chosen_idx[i] = int(r["chosen_idx"])
        cands = r["cands"]
        for k, c in enumerate(cands):
            cand_mask[i, k] = True
            cand_verb[i, k] = int(c["verb"])
            for fi, fv in c.get("feat", {}).items():
                cand_feat[i, k, int(fi)] = float(fv)
        raw_k[i] = int(r.get("raw_k", len(cands)))
        if r.get("is_korea"):
            world_feat[i, fnl.WORLD_SLOT_CIV_TRAIT, fnl.CIV_TRAIT_SPEC_SCI_IDX] = 1.0

    payload: Dict[str, Any] = {
        "sub_id": sub_id,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_mask": cand_mask,
        "chosen_idx": chosen_idx,
        "turn": turn,
    }
    if with_world_feat:
        payload["world_feat"] = world_feat
    if with_raw_k:
        payload["raw_k"] = raw_k
    np.savez(path, **payload)
    return path


def _write_synthetic_fct1(path: Path, *, use_fp16: bool = True, compress_gz: bool = False) -> Path:
    """Write a minimal valid FCT1 binary stream containing GP_SPACESHIP, GP_HURRY(WW), and GP_SS_MOVE."""
    fdtype = 1 if use_fp16 else 0
    f_dt = np.dtype("<f2") if use_fp16 else np.dtype("<f4")
    dw, dc = 24, 16
    chunks: List[bytes] = []
    # Header (24B)
    chunks.append(fnl._FCT1_HDR.pack(fnl._FCT1_MAGIC, fnl._FCT1_VERSION, dw, dc, fdtype, 0))

    # Frame 1: World (active slot 0 + slot 57 Korea)
    chunks.append(fnl._FCT1_FTYPE.pack(1))
    chunks.append(fnl._FCT1_WMETA.pack(1, 210, 0, 60, 40, 1, 2, 0, 0))
    type_id = np.zeros((64,), dtype=np.uint8)
    mask = np.zeros((64,), dtype=np.uint8)
    mask[0] = 1
    mask[57] = 1
    hex_qr = np.zeros((64, 2), dtype="<i2")
    rel_packed = np.zeros((1024,), dtype=np.uint8)
    w_active = np.zeros((2, dw), dtype=np.float32)
    w_active[0, 0] = 210.0 / 300.0
    w_active[1, fnl.CIV_TRAIT_SPEC_SCI_IDX] = 1.0
    chunks.extend([
        type_id.tobytes(),
        mask.tobytes(),
        hex_qr.tobytes(),
        rel_packed.tobytes(),
        w_active.astype(f_dt).tobytes(),
    ])

    # Frame 2 decisions in SUB_GREAT_PEOPLE (14):
    #   (a) true GP_SPACESHIP (verb=59, f0=4.0, f2=3.0, f12=1.0)
    #   (b) false-pos GP_HURRY World Wonder (verb=59, f0=9.8, f2=4.0, f12=1.0)
    #   (c) false-pos GP_SPACESHIP_TO_CAPITAL move (verb=57, f0=3.8, f2=2.8, f12=1.0)
    gp_specs = [
        (fnl.VERB_GP_ACTIVE, {0: 4.0, 2: 3.0, 12: 1.0}),
        (fnl.VERB_GP_ACTIVE, {0: 9.8, 2: 4.0, 12: 1.0}),
        (fnl.VERB_GP_MOVE, {0: 3.8, 2: 2.8, 12: 1.0}),
    ]
    for i, (verb, fdict) in enumerate(gp_specs):
        chunks.append(fnl._FCT1_FTYPE.pack(2))
        chunks.append(fnl._FCT1_DMETA.pack(210 + i, 0, fnl.SUB_GREAT_PEOPLE, 0, 0, 2, 1, 0, 0, 0, 0, -0.1, 0.5))
        act_feat = np.zeros((16,), dtype=f_dt)
        c_verb = np.asarray([verb, fnl.VERB_GP_SKIP], dtype=np.uint8)
        c_pad1 = np.zeros((2,), dtype=np.int8)
        c_rel = np.zeros((2, 2), dtype="<i2")
        c_feat = np.zeros((2, dc), dtype=np.float32)
        for fi, fv in fdict.items():
            c_feat[0, fi] = fv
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


class TestIntegrityAndHygiene(unittest.TestCase):
    def test_sha256_verification_enforces_identical_weights_and_distinct_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b21 = root / "v21.bin"
            b22 = root / "v22.bin"
            w_a = root / "armD.cvfc"
            w_b = root / "other.cvfc"
            b21.write_bytes(b"civ5-headless-v21-binary")
            b22.write_bytes(b"civ5-headless-v22-binary-patched")
            w_a.write_bytes(b"frozen-armD-weights-bytes")
            w_b.write_bytes(b"different-weights-bytes")

            # Clean pass: distinct binaries + identical frozen weights
            ok = fnl.verify_frozen_ab_integrity(
                v21_binary=str(b21),
                v22_binary=str(b22),
                weights=str(w_a),
                require_files_exist=True,
                strict=True,
            )
            self.assertTrue(ok["ok"])
            self.assertTrue(ok["binaries_distinct"])
            self.assertTrue(ok["weights_identical"])
            self.assertEqual(ok["v21_weights_sha256"], ok["v22_weights_sha256"])

            # Fail when v21 and v22 weights SHA256 differ
            with self.assertRaises(fnl.IntegrityError):
                fnl.verify_frozen_ab_integrity(
                    v21_binary=str(b21),
                    v22_binary=str(b22),
                    v21_weights_sha256=fnl.sha256_file(w_a),
                    v22_weights_sha256=fnl.sha256_file(w_b),
                    strict=True,
                )

            # Fail when v21 and v22 binary SHA256 are identical (stale upload catch)
            with self.assertRaises(fnl.IntegrityError):
                fnl.verify_frozen_ab_integrity(
                    v21_binary=str(b21),
                    v22_binary=str(b21),
                    weights=str(w_a),
                    strict=True,
                )

    def test_seed_hygiene_blocks_sealed_panel(self) -> None:
        ok = fnl.check_seed_hygiene(897401, 18, allow_sealed=False)
        self.assertTrue(ok["hygiene_ok"])
        self.assertEqual(ok["sealed_overlap"], 0)
        with self.assertRaises(fnl.IntegrityError):
            fnl.check_seed_hygiene(900001, 12, allow_sealed=False)
        allowed = fnl.check_seed_hygiene(900001, 12, allow_sealed=True)
        self.assertTrue(allowed["hygiene_ok"])
        self.assertEqual(allowed["sealed_overlap"], 12)


class TestEmergencyInterruptAndFourStageFunnel(unittest.TestCase):
    def test_reproduces_emergency_interrupt_silent_discard_and_v22_fix(self) -> None:
        """Reproduces v21 bEmergencyInterrupt accepted=true silent discard + truncation + INT_MAX + verb-18."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v21_dir = root / "v21"
            v22_dir = root / "v22"
            v21_dir.mkdir()
            v22_dir.mkdir()

            # Shared frozen Arm D binary/weights placeholders
            b21 = root / "bin_v21"
            b22 = root / "bin_v22"
            weights = root / "armD.cvfc"
            b21.write_bytes(b"v21-engine-code")
            b22.write_bytes(b"v22-engine-code")
            weights.write_bytes(b"frozen-armD-cvfc")
            w_sha = fnl.sha256_file(weights)
            b21_sha = fnl.sha256_file(b21)
            b22_sha = fnl.sha256_file(b22)

            # Decision bank rows for v21:
            #   - 2 SUB_CITY_PRODUCTION decisions where SS_PART is legal & picked by neural net (1 discarded by bEmergencyInterrupt!)
            #   - 1 SUB_CITY_PRODUCTION decision where APOLLO is legal & picked (discarded by bEmergencyInterrupt!)
            #   - 2 SUB_TRADE_ROUTE decisions: 1 TR_RELOCATE when active legal, 1 active external
            #   - 2 SUB_CITY_CITIZENS (Korea): 2 scientist staff picks (1 stripped by FixD!)
            #   - 2 SUB_CITY_COMBAT: lethal target (feat[8]=1.0) mislabeled as verb 17 instead of 18!
            #   - 3 SUB_GREAT_PEOPLE: 1 true GP_SPACESHIP, 1 GP_HURRY(WW), 1 GP_SS_MOVE
            v21_rows = [
                {
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_PROD_TRAIN, "feat": {12: 1.0, 0: 0.4}},  # SS part
                        {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {8: 1.0, 0: 0.3}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_PROD_TRAIN, "feat": {12: 1.0, 0: 0.5}},  # SS part
                        {"verb": fnl.VERB_PROD_TRAIN, "feat": {9: 1.0, 0: 0.2}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_PROD_CREATE, "feat": {12: 1.0, 0: 0.6}},  # Apollo
                        {"verb": fnl.VERB_PROD_CONSTRUCT, "feat": {8: 1.0, 0: 0.4}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_TRADE_ROUTE,
                    "chosen_idx": 1,
                    "cands": [
                        {"verb": 32, "feat": {8: 1.0, 9: 0.5}},
                        {"verb": fnl.VERB_TR_RELOCATE, "feat": {10: 1.0, 13: 1.0}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_TRADE_ROUTE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": 32, "feat": {8: 1.2, 9: 0.8}},
                        {"verb": fnl.VERB_TR_RELOCATE, "feat": {10: 1.0, 13: 1.0}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_CITY_CITIZENS,
                    "chosen_idx": 0,
                    "is_korea": True,
                    "cands": [
                        {"verb": 8, "feat": {13: 1.0, 5: 0.5}},
                        {"verb": 9, "feat": {13: 0.0, 5: 0.5}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_CITY_CITIZENS,
                    "chosen_idx": 0,
                    "is_korea": True,
                    "cands": [
                        {"verb": 8, "feat": {13: 1.0, 5: 0.5}},
                        {"verb": 9, "feat": {13: 0.0, 5: 0.5}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_CITY_COMBAT,
                    "chosen_idx": 0,
                    "cands": [
                        # v21 bug: feat[8]=1.0 (isKill) labeled as verb 17 instead of 18!
                        {"verb": fnl.VERB_CITY_COMBAT_STANDARD, "feat": {8: 1.0, 11: 0.0}},
                        {"verb": fnl.VERB_CITY_COMBAT_HOLD, "feat": {8: 0.0, 11: 0.0}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_GREAT_PEOPLE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_GP_ACTIVE, "feat": {0: 4.0, 2: 3.0, 12: 1.0}},  # true GP_SPACESHIP
                        {"verb": fnl.VERB_GP_SKIP, "feat": {}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_GREAT_PEOPLE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_GP_ACTIVE, "feat": {0: 9.8, 2: 4.0, 12: 1.0}},  # GP_HURRY World Wonder!
                        {"verb": fnl.VERB_GP_SKIP, "feat": {}},
                    ],
                },
                {
                    "sub_id": fnl.SUB_GREAT_PEOPLE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_GP_MOVE, "feat": {0: 3.8, 2: 2.8, 12: 1.0}},  # GP_SS_MOVE step!
                        {"verb": fnl.VERB_GP_SKIP, "feat": {}},
                    ],
                },
            ]
            _make_npz(v21_dir / "decisions.npz", v21_rows)

            # v21 override traces reproducing bEmergencyInterrupt (accepted=true discard!),
            # TruncateCandidatesByPriority (raw_k=78 -> kept_k=64 dropping SPACE_SS_PART),
            # FixD_StarvationGuard, and RivalDealAI_Sentinel INT_MAX!
            v21_traces = [
                {
                    "turn": 195,
                    "seat": 0,
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "requested_verb": fnl.VERB_PROD_TRAIN,
                    "requested_id": 142,
                    "chosen_tag": "UNIT_SS_BOOSTER",
                    "executed": False,
                    "audit_accepted": True,
                    "overridden_by": "EmergencyInterruptFilter",
                    "override_reason": "non_mil_def_discarded",
                    "state_delta": {"is_spaceship": True, "audit_accepted": True, "actual_executed": False},
                },
                {
                    "turn": 188,
                    "seat": 0,
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "requested_verb": fnl.VERB_PROD_CREATE,
                    "requested_id": 1,
                    "chosen_tag": "PROJECT_APOLLO_PROGRAM",
                    "executed": False,
                    "audit_accepted": True,
                    "overridden_by": "EmergencyInterruptFilter",
                    "override_reason": "non_mil_def_discarded",
                    "state_delta": {"is_spaceship": True, "audit_accepted": True, "actual_executed": False},
                },
                {
                    "turn": 190,
                    "seat": 0,
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "requested_verb": -1,
                    "requested_id": -1,
                    "executed": True,
                    "overridden_by": "TruncateCandidatesByPriority",
                    "override_reason": "raw_k_exceeded_64",
                    "state_delta": {"raw_k": 78, "kept_k": 64, "dropped_slices": ["SPACE_SS_PART"]},
                },
                {
                    "turn": 142,
                    "seat": 0,
                    "sub_id": fnl.SUB_CITY_CITIZENS,
                    "requested_verb": 8,
                    "requested_id": 99,
                    "executed": True,
                    "audit_accepted": True,
                    "overridden_by": "FixD_StarvationGuard",
                    "override_reason": "netFoodX100=-400_double_sub",
                    "state_delta": {"tot_specs_before": 3, "tot_specs_after": 0},
                },
                {
                    "turn": 65,
                    "seat": 0,
                    "sub_id": fnl.SUB_DIPLOMACY_PROACTIVE,
                    "requested_verb": fnl.VERB_DIPLO_COOP_TRADE,
                    "requested_id": 3,
                    "executed": False,
                    "overridden_by": "RivalDealAI_Sentinel",
                    "override_reason": "GetDealValue_INT_MAX",
                    "state_delta": {"deal_val": fnl.INT_MAX_SENTINEL},
                },
            ]
            (v21_dir / "override_trace.jsonl").write_text(
                "\n".join(json.dumps(x) for x in v21_traces) + "\n", encoding="utf-8"
            )

            # v22 rows: identical frozen weights, verb-18 fixed, zero silent discards, zero INT_MAX kills, zero truncation loss
            v22_rows = list(v21_rows)
            v22_rows[7] = {
                "sub_id": fnl.SUB_CITY_COMBAT,
                "chosen_idx": 0,
                "cands": [
                    {"verb": fnl.VERB_CITY_COMBAT_LETHAL, "feat": {8: 1.0, 11: 0.0}},
                    {"verb": fnl.VERB_CITY_COMBAT_HOLD, "feat": {8: 0.0, 11: 0.0}},
                ],
            }
            # In v22, the un-truncated SS part is also shown and picked, and Diplo luxury deal is shown and picked!
            v22_rows.append(
                {
                    "sub_id": fnl.SUB_DIPLOMACY_PROACTIVE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": fnl.VERB_DIPLO_COOP_TRADE, "feat": {0: 1.0}},
                        {"verb": fnl.VERB_DIPLO_WAIT_REJECT, "feat": {}},
                    ],
                }
            )
            _make_npz(v22_dir / "decisions.npz", v22_rows)
            (v22_dir / "override_trace.jsonl").write_text("", encoding="utf-8")

            # Add clean audit.json (cp_leak=0 on both!)
            (v21_dir / "audit.json").write_text(json.dumps({"cp_leak": 0, "unhandled": 0}), encoding="utf-8")
            (v22_dir / "audit.json").write_text(json.dumps({"cp_leak": 0, "unhandled": 0}), encoding="utf-8")

            v21_tel = fnl.load_arm_telemetry("v21", arm_dir=v21_dir)
            v22_tel = fnl.load_arm_telemetry("v22", arm_dir=v22_dir)
            integ = fnl.verify_frozen_ab_integrity(
                v21_binary_sha256=b21_sha,
                v22_binary_sha256=b22_sha,
                v21_weights_sha256=w_sha,
                v22_weights_sha256=w_sha,
                strict=True,
            )
            rep = fnl.compare_v21_vs_v22(v21_tel, v22_tel, integrity=integ, n_boot=200)

            self.assertEqual(rep["verdict"], "PASS_V22_CLEAN")
            self.assertTrue(rep["checks"]["v21_bug_reproduced"])
            self.assertTrue(rep["checks"]["v22_zero_accepted_true_but_discarded"])
            self.assertTrue(rep["checks"]["v21_cp_leak_zero"])
            self.assertTrue(rep["checks"]["v22_cp_leak_zero"])

            # Verify exact 4-stage funnel on v21 SPACE_SS_PART:
            #   2 shown + 1 dropped by truncation -> legal=3, shown=2, selected=2, 1 discarded -> executed=1!
            ss21 = rep["slice_comparison"]["SPACE_SS_PART"]["v21"]
            self.assertEqual(ss21["legal"], 3)
            self.assertEqual(ss21["shown"], 2)
            self.assertEqual(ss21["truncated_dropped"], 1)
            self.assertEqual(ss21["selected"], 2)
            self.assertEqual(ss21["accepted_true_but_discarded"], 1)
            self.assertEqual(ss21["emergency_interrupt_discards"], 1)
            self.assertEqual(ss21["executed"], 1)
            self.assertAlmostEqual(ss21["shown_over_legal"], 2.0 / 3.0, places=6)
            self.assertAlmostEqual(ss21["executed_over_selected"], 0.5, places=6)

            # Verify v22 SPACE_SS_PART executes cleanly (2/2)
            ss22 = rep["slice_comparison"]["SPACE_SS_PART"]["v22"]
            self.assertEqual(ss22["legal"], 2)
            self.assertEqual(ss22["shown"], 2)
            self.assertEqual(ss22["selected"], 2)
            self.assertEqual(ss22["executed"], 2)
            self.assertEqual(ss22["accepted_true_but_discarded"], 0)

            # Verify SUB_CITY_PRODUCTION subsystem-level truncation drop (raw_k=78 -> kept_k=64 => 14 dropped)
            prod21 = rep["subsystem_comparison"]["SUB_CITY_PRODUCTION"]["v21"]
            self.assertEqual(prod21["truncated_dropped"], 14)
            self.assertEqual(prod21["legal"], prod21["shown"] + 14)
            self.assertEqual(prod21["accepted_true_but_discarded"], 2)
            self.assertEqual(prod21["emergency_interrupt_discards"], 2)
            self.assertEqual(prod21["executed"], 1)

            # Verify SCIENTIST_STAFF FixD strip caught on v21, clean on v22
            sci21 = rep["slice_comparison"]["SCIENTIST_STAFF"]["v21"]
            self.assertEqual(sci21["selected"], 2)
            self.assertEqual(sci21["accepted_true_but_discarded"], 1)
            self.assertEqual(sci21["executed"], 1)
            self.assertEqual(rep["slice_comparison"]["SCIENTIST_STAFF"]["v22"]["executed"], 2)

            # Verify DIPLO_LUXURY_COOP INT_MAX sentinel kill caught on v21, unblocked on v22
            dip21 = rep["slice_comparison"]["DIPLO_LUXURY_COOP"]["v21"]
            self.assertEqual(dip21["sentinel_pruned"], 1)
            self.assertEqual(dip21["legal"], 1)
            self.assertEqual(dip21["shown"], 0)
            self.assertEqual(rep["v21"]["diagnostics"]["diplomacy"]["int_max_sentinel_kills"], 1)
            self.assertEqual(rep["v22"]["diagnostics"]["diplomacy"]["int_max_sentinel_kills"], 0)
            self.assertEqual(rep["slice_comparison"]["DIPLO_LUXURY_COOP"]["v22"]["executed"], 1)

            # Verify SUB_CITY_COMBAT verb-18 bug caught on v21, fixed on v22
            self.assertEqual(rep["v21"]["diagnostics"]["city_combat"]["verb18_mislabeled_kills"], 1)
            self.assertEqual(rep["v22"]["diagnostics"]["city_combat"]["verb18_mislabeled_kills"], 0)

            # Verify SUB_GREAT_PEOPLE SS-part false-positive reconciliation
            sp21 = rep["v21"]["diagnostics"]["space_reconciliation"]
            self.assertEqual(sp21["gp_ss_legacy_eval_formula"], 3)
            self.assertEqual(sp21["gp_ss_add_true"], 1)
            self.assertEqual(sp21["gp_hurry_ww_false_pos"], 1)
            self.assertEqual(sp21["gp_ss_move_false_pos"], 1)

            # Verify Markdown renders cleanly without exceptions
            md = fnl.render_markdown_report(rep)
            self.assertIn("PASS_V22_CLEAN", md)
            self.assertIn("SPACE_SS_PART", md)
            self.assertIn("GP_HURRY", md)

    def test_v22_fails_gate_if_silent_discard_or_cp_leak_remains(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v21_dir = root / "v21"
            v22_dir = root / "v22"
            v21_dir.mkdir()
            v22_dir.mkdir()

            rows = [
                {
                    "sub_id": fnl.SUB_CITY_PRODUCTION,
                    "chosen_idx": 0,
                    "cands": [{"verb": fnl.VERB_PROD_TRAIN, "feat": {12: 1.0}}],
                }
            ]
            _make_npz(v21_dir / "d.npz", rows)
            _make_npz(v22_dir / "d.npz", rows)
            (v22_dir / "override_trace.jsonl").write_text(
                json.dumps(
                    {
                        "turn": 200,
                        "seat": 0,
                        "sub_id": fnl.SUB_CITY_PRODUCTION,
                        "requested_verb": fnl.VERB_PROD_TRAIN,
                        "requested_id": 142,
                        "executed": False,
                        "audit_accepted": True,
                        "overridden_by": "EmergencyInterruptFilter",
                        "override_reason": "non_mil_def_discarded",
                        "state_delta": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            integ = fnl.verify_frozen_ab_integrity(
                v21_binary_sha256="a" * 64,
                v22_binary_sha256="b" * 64,
                v21_weights_sha256="c" * 64,
                v22_weights_sha256="c" * 64,
                strict=True,
            )
            rep = fnl.compare_v21_vs_v22(
                fnl.load_arm_telemetry("v21", arm_dir=v21_dir),
                fnl.load_arm_telemetry("v22", arm_dir=v22_dir),
                integrity=integ,
                n_boot=100,
            )
            self.assertEqual(rep["verdict"], "FAIL_V22_ENGINE_BUGS_REMAIN")
            self.assertFalse(rep["checks"]["v22_zero_accepted_true_but_discarded"])

            # Now test cp_leak > 0 on v22 -> FAIL_INTEGRITY
            (v22_dir / "override_trace.jsonl").write_text("", encoding="utf-8")
            (v22_dir / "audit.json").write_text(json.dumps({"cp_leak": 2}), encoding="utf-8")
            rep_leak = fnl.compare_v21_vs_v22(
                fnl.load_arm_telemetry("v21", arm_dir=v21_dir),
                fnl.load_arm_telemetry("v22", arm_dir=v22_dir),
                integrity=integ,
                n_boot=100,
            )
            self.assertEqual(rep_leak["verdict"], "FAIL_INTEGRITY")
            self.assertFalse(rep_leak["checks"]["v22_cp_leak_zero"])


class TestFct1BinaryReaderAndTurn0PairedStats(unittest.TestCase):
    def test_zero_torch_fct1_reader_fp16_and_fp32_gz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p16 = _write_synthetic_fct1(root / "g16.fct1", use_fp16=True, compress_gz=False)
            p32 = _write_synthetic_fct1(root / "g32.fct1.gz", use_fp16=False, compress_gz=True)

            b16 = fnl.load_fct1_decision_bank(p16, seat=0)
            b32 = fnl.load_fct1_decision_bank(p32, seat=0)
            self.assertEqual(b16.size, 3)
            self.assertEqual(b32.size, 3)

            tel = fnl.ArmTelemetry(label="v21", bank=b16)
            fun = fnl.compute_arm_funnel(tel)
            sp = fun["diagnostics"]["space_reconciliation"]
            self.assertEqual(sp["gp_ss_legacy_eval_formula"], 3)
            self.assertEqual(sp["gp_ss_add_true"], 1)
            self.assertEqual(sp["gp_hurry_ww_false_pos"], 1)
            self.assertEqual(sp["gp_ss_move_false_pos"], 1)

    def test_paired_turn0_king_deity_cutoffs_and_holm_bonferroni(self) -> None:
        v21_eval: List[Dict[str, Any]] = []
        v22_eval: List[Dict[str, Any]] = []
        maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]

        # 12 paired King games: v21 wins 1 Non-Time + 1 Time + 4 T360 cutoffs + 6 rival wins
        #                       v22 wins 8 Non-Time + 1 Time + 1 T360 cutoff + 2 rival wins
        for i in range(12):
            seed = 897401 + i
            mp = maps[i % 3]
            # v21 King
            v21_nt = i == 0
            v21_time = i == 1
            v21_cutoff = i in (2, 3, 4, 5)
            v21_eval.append(
                {
                    "difficulty": "king",
                    "map": mp,
                    "seed": seed,
                    "seat": 0,
                    "rc": 0,
                    "engine_hash": "1" * 64,
                    "weights_sha256": "9" * 64,
                    "official_ended": not v21_cutoff,
                    "official_win": v21_nt or v21_time,
                    "non_time_win": v21_nt,
                    "time_win": v21_time,
                    "rival_win": (not v21_cutoff) and not (v21_nt or v21_time),
                    "victory_type": "SPACE" if v21_nt else ("TIME" if v21_time else "NONE"),
                    "zero_wonder_vts_rank": 1 if i < 3 else 3,
                    "t100_cities": 3,
                    "t100_workers": 2,
                    "t200_sci": 120.0 + i,
                    "bankrupt_turns": 60.0,
                    "cp_leak": 0,
                    "forced_probe_actions": 0,
                }
            )
            # v22 King
            v22_nt = i < 8
            v22_time = i == 8
            v22_cutoff = i == 9
            v22_eval.append(
                {
                    "difficulty": "king",
                    "map": mp,
                    "seed": seed,
                    "seat": 0,
                    "rc": 0,
                    "engine_hash": "2" * 64,
                    "weights_sha256": "9" * 64,
                    "official_ended": not v22_cutoff,
                    "official_win": v22_nt or v22_time,
                    "non_time_win": v22_nt,
                    "time_win": v22_time,
                    "rival_win": (not v22_cutoff) and not (v22_nt or v22_time),
                    "victory_type": "SPACE" if v22_nt else ("TIME" if v22_time else "NONE"),
                    "zero_wonder_vts_rank": 1 if i < 9 else 2,
                    "t100_cities": 4,
                    "t100_workers": 3,
                    "t200_sci": 165.0 + i,
                    "bankrupt_turns": 22.0,
                    "cp_leak": 0,
                    "forced_probe_actions": 0,
                }
            )

        # 6 paired Deity games
        for i in range(6):
            seed = 897401 + i
            mp = maps[i % 3]
            v21_eval.append(
                {
                    "difficulty": "deity",
                    "map": mp,
                    "seed": seed,
                    "seat": 0,
                    "rc": 0,
                    "engine_hash": "1" * 64,
                    "weights_sha256": "9" * 64,
                    "official_ended": True,
                    "official_win": False,
                    "non_time_win": False,
                    "time_win": False,
                    "rival_win": True,
                    "victory_type": "SPACE",
                    "zero_wonder_vts_rank": 5,
                    "t200_sci": 55.0,
                    "bankrupt_turns": 75.0,
                    "cp_leak": 0,
                }
            )
            v22_eval.append(
                {
                    "difficulty": "deity",
                    "map": mp,
                    "seed": seed,
                    "seat": 0,
                    "rc": 0,
                    "engine_hash": "2" * 64,
                    "weights_sha256": "9" * 64,
                    "official_ended": True,
                    "official_win": i == 0,
                    "non_time_win": i == 0,
                    "time_win": False,
                    "rival_win": i != 0,
                    "victory_type": "SPACE",
                    "zero_wonder_vts_rank": 2 if i == 0 else 4,
                    "t200_sci": 105.0,
                    "bankrupt_turns": 35.0,
                    "cp_leak": 0,
                }
            )

        t0 = fnl.compare_turn0_paired(v21_eval, v22_eval, n_boot=300)
        self.assertEqual(t0["n_paired_total"], 18)
        king = t0["by_difficulty"]["king"]
        self.assertAlmostEqual(king["v21"]["non_time_win_pct"], 1.0 / 12.0, places=6)
        self.assertAlmostEqual(king["v21"]["time_win_pct"], 1.0 / 12.0, places=6)
        self.assertAlmostEqual(king["v21"]["t360_cutoff_pct"], 4.0 / 12.0, places=6)
        self.assertAlmostEqual(king["v22"]["non_time_win_pct"], 8.0 / 12.0, places=6)
        self.assertAlmostEqual(king["v22"]["time_win_pct"], 1.0 / 12.0, places=6)
        self.assertAlmostEqual(king["v22"]["t360_cutoff_pct"], 1.0 / 12.0, places=6)

        # Paired Non-Time W-L-D on King: 7W-0L-5D -> raw McNemar p = 2*(1/128) = 0.015625
        nt = king["paired_binary"]["non_time_win"]
        self.assertEqual(nt["wld"], "7-0-5")
        self.assertAlmostEqual(nt["mcnemar_p"], 0.015625, places=6)
        self.assertIsNotNone(nt["holm_p"])
        self.assertGreaterEqual(nt["holm_p"], nt["mcnemar_p"])
        self.assertAlmostEqual(king["paired_continuous"]["t200_sci"]["delta"], 45.0, places=6)
        self.assertAlmostEqual(king["paired_continuous"]["bankrupt_turns"]["delta"], -38.0, places=6)


class TestCLIDryRunParseOnlyAndManifestCompat(unittest.TestCase):
    def test_cli_dry_run_and_parse_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b21 = root / "v21"
            b22 = root / "v22"
            w = root / "armD.cvfc"
            b21.write_bytes(b"bin-v21")
            b22.write_bytes(b"bin-v22")
            w.write_bytes(b"frozen-armD")

            # Dry-run creates plan JSON & MD without launching VMs
            rc = fnl.main([
                "--dry-run",
                "--v21-binary", str(b21),
                "--v22-binary", str(b22),
                "--weights", str(w),
                "--difficulties", "king,deity",
                "--seed-start", "897401",
                "--n-seeds", "6",
                "--out-dir", str(root / "plan_out"),
                "--json-out", str(root / "plan_out" / "plan.json"),
                "--md-out", str(root / "plan_out" / "plan.md"),
            ])
            self.assertEqual(rc, 0)
            plan = json.loads((root / "plan_out" / "plan.json").read_text(encoding="utf-8"))
            self.assertTrue(plan["integrity"]["ok"])
            self.assertTrue(plan["integrity"]["weights_identical"])
            self.assertTrue(plan["integrity"]["binaries_distinct"])
            self.assertEqual(plan["config"]["difficulties"], ["king", "deity"])
            self.assertTrue(plan["phase_b_turn0"]["enabled"])

            # Parse-only end-to-end with --fail-on-error
            v21_d = root / "arm21"
            v22_d = root / "arm22"
            v21_d.mkdir()
            v22_d.mkdir()
            rows = [
                {
                    "sub_id": fnl.SUB_TRADE_ROUTE,
                    "chosen_idx": 0,
                    "cands": [
                        {"verb": 32, "feat": {8: 1.0}},
                        {"verb": fnl.VERB_TR_RELOCATE, "feat": {10: 1.0, 13: 1.0}},
                    ],
                }
            ]
            _make_npz(v21_d / "b.npz", rows)
            _make_npz(v22_d / "b.npz", rows)
            rc2 = fnl.main([
                "--parse-only",
                "--v21-dir", str(v21_d),
                "--v22-dir", str(v22_d),
                "--v21-binary", str(b21),
                "--v22-binary", str(b22),
                "--weights", str(w),
                "--json-out", str(root / "rep.json"),
                "--md-out", str(root / "rep.md"),
                "--fail-on-error",
            ])
            self.assertEqual(rc2, 0)
            rep = json.loads((root / "rep.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "PASS_V22_CLEAN")
            self.assertTrue((root / "rep.md").is_file())

    def test_c12_engine_manifest_validates_with_fc_cf_engine(self) -> None:
        manifest_path = REPO_ROOT / "configs" / "cf_experiments" / "c12_engine_v22_vs_v21_ab.json"
        m = cfe.load_manifest(manifest_path)
        self.assertEqual(m.name, "c12_engine_v22_vs_v21_ab")
        self.assertTrue(m.paired_seeds)
        self.assertTrue(m.integrity.strict_zero_cp_leak)
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(raw["pre_training_gate"])
        self.assertEqual(raw["paired_binary_ab"]["validator_script"], "scripts/fc_v21_vs_v22_funnel.py")
        self.assertEqual(raw["funnel_verification"]["stages"], ["legal", "shown", "selected", "executed"])
        self.assertEqual(raw["fresh_turn0_validation"]["difficulties"], ["king", "deity"])
        self.assertEqual(raw["funnel_verification"]["trace_overrides_env"]["CIV5_FC_TRACE_OVERRIDES"], "1")


if __name__ == "__main__":
    unittest.main()
