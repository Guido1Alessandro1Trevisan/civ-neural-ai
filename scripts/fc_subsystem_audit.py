#!/usr/bin/env python3
"""Permanent Full-Control Subsystem Invariant & Legacy-Override Diagnostic Auditor.

Ingests any combination of:
  - `.npz` decision banks (e.g., `forgetting_probe*.npz`, preserve/space banks)
  - `.fct1` / `.fct1.gz` binary C++ telemetry streams (`CivFCNet::FCT1Recorder`)
  - `eval_games.jsonl` per-game evaluation summaries (`scripts/fc_eval.py`)
  - Override-trace JSONLs (`CIV5_FC_TRACE_OVERRIDES=1`, `probe1_trace`, `probe2_funnel`,
    or `CommandTraceEntry` logs)

Checks all 8 critical Civ 5 Full-Control subsystems plus cross-subsystem neural
requested-vs-executed override integrity, emitting a structured JSON report and
a Markdown diagnostic table with PASS / WARN / FAIL severity flags.

Usage:
  PYTHONPATH=src .venv/bin/python3 scripts/fc_subsystem_audit.py \
      --npz data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz \
      --eval-jsonl runs/phaseB2_schema_aligned/eval_l2/eval_games.jsonl \
      --trace-jsonl /tmp/fc_override_trace.jsonl \
      --json-out /tmp/fc_subsystem_audit.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ============================================================================
# Canonical C++ Subsystem & Verb Constants (CivFullControlCore.h / Net.h)
# ============================================================================

SUB_RESEARCH = 0
SUB_CITY_PRODUCTION = 1
SUB_CITY_CITIZENS = 2
SUB_CITY_PURCHASE = 3
SUB_CITY_COMBAT = 4
SUB_CITY_CONQUEST = 5
SUB_POLICY_CIVICS = 6
SUB_RELIGION = 7
SUB_TRADE_ROUTE = 8
SUB_SETTLER_WORKER = 9
SUB_MILITARY_OP = 10
SUB_UNIT_ORDER = 11
SUB_DIPLOMACY_PROACTIVE = 12
SUB_ESPIONAGE_CONGRESS = 13
SUB_GREAT_PEOPLE = 14

SUBSYSTEM_NAMES: Dict[int, str] = {
    0: "SUB_RESEARCH",
    1: "SUB_CITY_PRODUCTION",
    2: "SUB_CITY_CITIZENS",
    3: "SUB_CITY_PURCHASE",
    4: "SUB_CITY_COMBAT",
    5: "SUB_CITY_CONQUEST",
    6: "SUB_POLICY_CIVICS",
    7: "SUB_RELIGION",
    8: "SUB_TRADE_ROUTE",
    9: "SUB_SETTLER_WORKER",
    10: "SUB_MILITARY_OP",
    11: "SUB_UNIT_ORDER",
    12: "SUB_DIPLOMACY_PROACTIVE",
    13: "SUB_ESPIONAGE_CONGRESS",
    14: "SUB_GREAT_PEOPLE",
}

WORLD_SLOT_EMP = 0
WORLD_SLOT_CIV_TRAIT = 57
CIV_TRAIT_SPEC_SCI_IDX = 3  # CivFullControlNet.h:4934 tf[3] = specSci / 2.0f (Korea = 1.0)
INT_MAX_SENTINEL = 2147483647

# Canonical verb IDs (CivFullControlNet.h:3503-3623)
VERB_PROD_TRAIN = 4
VERB_PROD_CONSTRUCT = 5
VERB_PROD_CREATE = 6
VERB_PROD_MAINTAIN = 7

VERB_CITY_COMBAT_HOLD = 16
VERB_CITY_COMBAT_FIRE = (17, 18, 19)

VERB_TR_ACTIVE = (32, 33, 34)
VERB_TR_RELOCATE = 35

VERB_SW_WORK_OR_FOUND = 36
VERB_SW_MOVE = 37
VERB_SW_RETREAT = 38
VERB_SW_WAIT = 39

VERB_UNIT_ATTACK = (44, 45, 46, 47)
VERB_UNIT_MOVE = 60
VERB_UNIT_HEAL_FORTIFY = (61, 62)
VERB_UNIT_SKIP = 63

VERB_DIPLO_WAIT_REJECT = 48
VERB_DIPLO_PEACE_ACCEPT = 49
VERB_DIPLO_HOSTILE = 50
VERB_DIPLO_COOP_TRADE = 51

VERB_GP_SKIP = 56
VERB_GP_MOVE = 57
VERB_GP_BUILD_IMP = 58
VERB_GP_ACTIVE = 59

SEVERITY_ORDER: Dict[str, int] = {"PASS": 0, "WARN": 1, "FAIL": 2}


def _worst_status(*statuses: str) -> str:
    best = "PASS"
    for s in statuses:
        if SEVERITY_ORDER.get(s, 0) > SEVERITY_ORDER.get(best, 0):
            best = s
    return best


def _safe_rate(num: int, denom: int) -> Optional[float]:
    if denom <= 0:
        return None
    return float(num) / float(denom)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.1f}%"


# ============================================================================
# Unified In-Memory Decision & Telemetry Container
# ============================================================================

@dataclass
class DecisionBank:
    """Normalized array view across `.npz` banks and `.fct1` streams."""

    sub_id: np.ndarray        # [N] int64
    cand_feat: np.ndarray     # [N, K, 16] float32
    cand_verb: np.ndarray     # [N, K] int64
    cand_mask: np.ndarray     # [N, K] bool
    chosen_idx: np.ndarray    # [N] int64
    world_feat: Optional[np.ndarray] = None  # [N, 64, 24] float32
    turn: Optional[np.ndarray] = None        # [N] int64

    @property
    def size(self) -> int:
        return int(self.sub_id.shape[0])

    @classmethod
    def empty(cls) -> "DecisionBank":
        return cls(
            sub_id=np.zeros((0,), dtype=np.int64),
            cand_feat=np.zeros((0, 64, 16), dtype=np.float32),
            cand_verb=np.zeros((0, 64), dtype=np.int64),
            cand_mask=np.zeros((0, 64), dtype=np.bool_),
            chosen_idx=np.zeros((0,), dtype=np.int64),
            world_feat=np.zeros((0, 64, 24), dtype=np.float32),
            turn=np.zeros((0,), dtype=np.int64),
        )


def _pad_last_k(arr: np.ndarray, target_k: int, fill_value: Any = 0) -> np.ndarray:
    cur_k = int(arr.shape[1])
    if cur_k == target_k:
        return arr
    if cur_k > target_k:
        return arr[:, :target_k]
    pad_shape = list(arr.shape)
    pad_shape[1] = target_k - cur_k
    pad = np.full(pad_shape, fill_value, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)


def concat_decision_banks(banks: Sequence[DecisionBank]) -> DecisionBank:
    non_empty = [b for b in banks if b.size > 0]
    if not non_empty:
        return DecisionBank.empty()
    max_k = max(int(b.cand_mask.shape[1]) for b in non_empty)
    has_wf = all(b.world_feat is not None for b in non_empty)
    has_turn = all(b.turn is not None for b in non_empty)
    return DecisionBank(
        sub_id=np.concatenate([b.sub_id for b in non_empty], axis=0),
        cand_feat=np.concatenate([_pad_last_k(b.cand_feat, max_k, 0.0) for b in non_empty], axis=0),
        cand_verb=np.concatenate([_pad_last_k(b.cand_verb, max_k, 0) for b in non_empty], axis=0),
        cand_mask=np.concatenate([_pad_last_k(b.cand_mask, max_k, False) for b in non_empty], axis=0),
        chosen_idx=np.concatenate([b.chosen_idx for b in non_empty], axis=0),
        world_feat=np.concatenate([b.world_feat for b in non_empty], axis=0) if has_wf else None,  # type: ignore[arg-type]
        turn=np.concatenate([b.turn for b in non_empty], axis=0) if has_turn else None,  # type: ignore[arg-type]
    )


def load_npz_decision_bank(path: Path) -> DecisionBank:
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        sub_id = np.asarray(z["sub_id"], dtype=np.int64)
        cand_feat = np.asarray(z["cand_feat"], dtype=np.float32)
        cand_verb = np.asarray(z["cand_verb"], dtype=np.int64)
        cand_mask = np.asarray(z["cand_mask"], dtype=np.bool_)
        if "chosen_idx" in files:
            chosen_idx = np.asarray(z["chosen_idx"], dtype=np.int64)
        elif "action" in files:
            chosen_idx = np.asarray(z["action"], dtype=np.int64)
        elif "target" in files:
            chosen_idx = np.asarray(z["target"], dtype=np.int64)
        else:
            chosen_idx = np.zeros((sub_id.shape[0],), dtype=np.int64)

        world_feat = np.asarray(z["world_feat"], dtype=np.float32) if "world_feat" in files else None
        if "turn" in files:
            turn = np.asarray(z["turn"], dtype=np.int64)
        elif world_feat is not None and world_feat.ndim == 3 and world_feat.shape[2] > 0:
            turn = np.rint(world_feat[:, WORLD_SLOT_EMP, 0] * 300.0).astype(np.int64)
        else:
            turn = np.zeros((sub_id.shape[0],), dtype=np.int64)

    return DecisionBank(
        sub_id=sub_id,
        cand_feat=cand_feat,
        cand_verb=cand_verb,
        cand_mask=cand_mask,
        chosen_idx=chosen_idx,
        world_feat=world_feat,
        turn=turn,
    )


def load_fct1_decision_bank(path: Path) -> DecisionBank:
    from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream  # lazy import

    stream = read_cpp_fct1_stream(path, unpack_rel=False, allow_truncated=True)
    n = len(stream.decisions)
    if n == 0:
        return DecisionBank.empty()

    k_max = max(max((int(d.num_cands) for d in stream.decisions), default=1), 1)
    k_max = min(max(k_max, 1), 64)
    sub_id = np.zeros((n,), dtype=np.int64)
    cand_feat = np.zeros((n, k_max, 16), dtype=np.float32)
    cand_verb = np.zeros((n, k_max), dtype=np.int64)
    cand_mask = np.zeros((n, k_max), dtype=np.bool_)
    chosen_idx = np.zeros((n,), dtype=np.int64)
    world_feat = np.zeros((n, 64, 24), dtype=np.float32)
    turn = np.zeros((n,), dtype=np.int64)

    for i, dec in enumerate(stream.decisions):
        sub_id[i] = int(dec.sub_id)
        turn[i] = int(dec.turn)
        k = min(int(dec.num_cands), k_max)
        if k > 0:
            cand_feat[i, :k, :] = dec.cand_feat[:k, :16]
            cand_verb[i, :k] = dec.cand_verb[:k]
            cand_mask[i, :k] = True
        chosen_idx[i] = int(dec.chosen_idx)
        wf = stream.get_world(dec.seat, dec.world_epoch_id)
        if wf is not None:
            world_feat[i] = wf.feat

    return DecisionBank(
        sub_id=sub_id,
        cand_feat=cand_feat,
        cand_verb=cand_verb,
        cand_mask=cand_mask,
        chosen_idx=chosen_idx,
        world_feat=world_feat,
        turn=turn,
    )


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def partition_jsonl_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Classify JSONL rows into (eval_games, override_traces, probe1_traces, probe2_funnels)."""
    eval_games: List[Dict[str, Any]] = []
    override_traces: List[Dict[str, Any]] = []
    probe1_traces: List[Dict[str, Any]] = []
    probe2_funnels: List[Dict[str, Any]] = []

    for r in rows:
        d = dict(r)
        rtype = str(d.get("type", ""))
        if rtype == "probe1_trace":
            probe1_traces.append(d)
        elif rtype == "probe2_funnel":
            probe2_funnels.append(d)
        elif "overridden_by" in d or "override_reason" in d or "requested_verb" in d:
            override_traces.append(d)
        elif "deferred_or_interrupted" in d and "command" in d:
            # Convert CommandTraceEntry into normalized override trace entry
            deferred = str(d.get("deferred_or_interrupted", "") or "")
            executed = bool(d.get("executed", True))
            override_traces.append(
                {
                    "turn": int(d.get("turn", 0)),
                    "seat": int(d.get("seat", 0)),
                    "sub_id": d.get("sub_id", d.get("subsystem", -1)),
                    "requested_verb": -1,
                    "requested_id": d.get("command", ""),
                    "executed": executed,
                    "overridden_by": "CommandTraceInterrupt" if (deferred or not executed) else "",
                    "override_reason": deferred or ("not_executed" if not executed else ""),
                    "state_delta": {},
                }
            )
        elif "cp_leak" in d or "official_win" in d or "apollo_offered" in d or "t100_cities" in d:
            eval_games.append(d)
    return eval_games, override_traces, probe1_traces, probe2_funnels


# ============================================================================
# Per-Subsystem Invariant Evaluators
# ============================================================================

def _valid_decision_rows(bank: DecisionBank, target_sub: int) -> np.ndarray:
    if bank.size == 0:
        return np.zeros((0,), dtype=np.int64)
    legal_cnt = bank.cand_mask.sum(axis=1)
    chosen_ok = (bank.chosen_idx >= 0) & (bank.chosen_idx < bank.cand_mask.shape[1])
    rows = np.nonzero((bank.sub_id == target_sub) & (legal_cnt >= 1) & chosen_ok)[0]
    if rows.size == 0:
        return rows
    # Ensure chosen_idx points to a legal slot
    is_legal_pick = bank.cand_mask[rows, bank.chosen_idx[rows]]
    return rows[is_legal_pick]


def audit_city_citizens(
    bank: DecisionBank,
    probe1_traces: Sequence[Mapping[str, Any]],
    override_traces: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_CITY_CITIZENS)
    n_total = int(rows.size)
    open_slot_n = 0
    staff_sci_picks = 0
    korea_open_slot_n = 0
    korea_staff_sci_picks = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        cf = bank.cand_feat[idx, m]
        ch = int(bank.chosen_idx[idx])
        ch_feat = bank.cand_feat[idx, ch]
        has_explicit_staff = bool(np.any(cf[:, 13] > 0.5))
        has_sci_slots = bool(np.any(cf[:, 5] > 0.05)) or has_explicit_staff
        is_korea = bool(
            bank.world_feat is not None
            and bank.world_feat.shape[1] > WORLD_SLOT_CIV_TRAIT
            and float(bank.world_feat[idx, WORLD_SLOT_CIV_TRAIT, CIV_TRAIT_SPEC_SCI_IDX]) > 0.5
        )
        if has_sci_slots and has_explicit_staff:
            open_slot_n += 1
            picked_staff = bool(ch_feat[13] > 0.5)
            if picked_staff:
                staff_sci_picks += 1
            if is_korea:
                korea_open_slot_n += 1
                if picked_staff:
                    korea_staff_sci_picks += 1

    # Probe 1 trace inspection (catches Fix D stripping Korea / non-Scientist specialists)
    p1_total = len(probe1_traces)
    p1_korea_open = 0
    p1_korea_worked_any = 0
    p1_non_sci_open = 0
    p1_non_sci_worked = 0
    p1_food_secure_stripped = 0
    for tr in probe1_traces:
        civ = str(tr.get("civ", "")).upper()
        is_kr = "KOREA" in civ
        sci_slots = int(tr.get("sci_slots", 0) or 0)
        all_slots = int(tr.get("all_slots", sci_slots) or 0)
        sci_worked = int(tr.get("sci_worked", 0) or 0)
        tot_specs = int(tr.get("tot_specs", sci_worked) or 0)
        net_food_pre = int(tr.get("net_food_pre", 0) or 0)
        if all_slots > sci_slots:
            p1_non_sci_open += 1
            if tot_specs > sci_worked:
                p1_non_sci_worked += 1
        if is_kr and all_slots > 0:
            p1_korea_open += 1
            if tot_specs > 0:
                p1_korea_worked_any += 1
            if net_food_pre >= 200 and tot_specs == 0 and str(tr.get("probe_forced_action", "none")) != "alt_tile":
                p1_food_secure_stripped += 1

    # Override trace inspection for Fix D / citizen stripping
    strip_overrides = 0
    for ov in override_traces:
        sub_val = ov.get("sub_id", -1)
        is_cit = (sub_val == SUB_CITY_CITIZENS) or (str(sub_val) == "SUB_CITY_CITIZENS")
        if not is_cit:
            continue
        ob = str(ov.get("overridden_by", "") or "")
        reason = str(ov.get("override_reason", "") or "")
        if ob or reason:
            if "fixd" in ob.lower() or "specialist" in reason.lower() or "netfood" in reason.lower() or "strip" in reason.lower():
                strip_overrides += 1

    staff_rate = _safe_rate(staff_sci_picks, open_slot_n)
    korea_staff_rate = _safe_rate(korea_staff_sci_picks, korea_open_slot_n)
    p1_korea_rate = _safe_rate(p1_korea_worked_any, p1_korea_open)
    p1_non_sci_rate = _safe_rate(p1_non_sci_worked, p1_non_sci_open)

    status = "PASS"
    notes: List[str] = []
    if strip_overrides > 0:
        status = _worst_status(status, "FAIL")
        notes.append(f"FixD/specialist strip overrides={strip_overrides}")
    if p1_food_secure_stripped > 0 and p1_korea_rate is not None and p1_korea_rate < 0.20:
        status = _worst_status(status, "FAIL")
        notes.append(f"Korea food-secure specialists stripped ({p1_food_secure_stripped}/{p1_korea_open})")
    if korea_open_slot_n >= 3 and korea_staff_rate is not None:
        if korea_staff_rate < 0.15:
            status = _worst_status(status, "FAIL")
            notes.append(f"Korea open-slot staffing {_fmt_pct(korea_staff_rate)} < 15%")
        elif korea_staff_rate < 0.40:
            status = _worst_status(status, "WARN")
            notes.append(f"Korea open-slot staffing {_fmt_pct(korea_staff_rate)} < 40%")
    if open_slot_n >= 10 and staff_rate is not None:
        if staff_rate < 0.05:
            status = _worst_status(status, "FAIL")
            notes.append(f"Overall scientist staffing {_fmt_pct(staff_rate)} < 5%")
        elif staff_rate < 0.20:
            status = _worst_status(status, "WARN")
            notes.append(f"Overall scientist staffing {_fmt_pct(staff_rate)} < 20%")
    if p1_non_sci_open >= 3 and p1_non_sci_rate is not None and p1_non_sci_rate == 0.0:
        status = _worst_status(status, "WARN")
        notes.append(f"Non-Scientist specialists 0/{p1_non_sci_open} staffed")

    return {
        "subsystem": "SUB_CITY_CITIZENS",
        "sub_id": SUB_CITY_CITIZENS,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "open_slot_decisions": open_slot_n,
            "staff_sci_picks": staff_sci_picks,
            "staff_sci_rate": staff_rate,
            "korea_open_slot_decisions": korea_open_slot_n,
            "korea_staff_sci_picks": korea_staff_sci_picks,
            "korea_staff_sci_rate": korea_staff_rate,
            "probe1_rows": p1_total,
            "probe1_korea_staff_rate": p1_korea_rate,
            "probe1_non_sci_staff_rate": p1_non_sci_rate,
            "probe1_korea_food_secure_stripped": p1_food_secure_stripped,
            "specialist_strip_overrides": strip_overrides,
        },
        "summary": (
            f"sci_staff={_fmt_pct(staff_rate)} ({staff_sci_picks}/{open_slot_n}), "
            f"korea={_fmt_pct(korea_staff_rate if korea_staff_rate is not None else p1_korea_rate)}, "
            f"strip_ov={strip_overrides}"
        ),
        "notes": notes,
    }


def audit_trade_route(bank: DecisionBank) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_TRADE_ROUTE)
    n_total = int(rows.size)
    both_legal = 0
    reloc_when_active = 0
    total_reloc = 0
    total_active = 0
    internal_picks = 0
    external_picks = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        cf = bank.cand_feat[idx, m]
        ch = int(bank.chosen_idx[idx])
        ch_verb = int(bank.cand_verb[idx, ch])
        ch_is_reloc = (ch_verb == VERB_TR_RELOCATE) or (float(bank.cand_feat[idx, ch, 13]) > 0.5)
        has_active = bool(np.any(np.isin(verbs, VERB_TR_ACTIVE)))
        has_reloc = bool(np.any((verbs == VERB_TR_RELOCATE) | (cf[:, 13] > 0.5)))

        if ch_is_reloc:
            total_reloc += 1
        elif ch_verb in VERB_TR_ACTIVE:
            total_active += 1
            if ch_verb in (33, 34):
                internal_picks += 1
            else:
                external_picks += 1

        if has_active and has_reloc:
            both_legal += 1
            if ch_is_reloc:
                reloc_when_active += 1

    reloc_pingpong_rate = _safe_rate(reloc_when_active, both_legal)
    overall_reloc_rate = _safe_rate(total_reloc, n_total)

    status = "PASS"
    notes: List[str] = []
    if both_legal >= 3 and reloc_pingpong_rate is not None:
        if reloc_pingpong_rate >= 0.50:
            status = _worst_status(status, "FAIL")
            notes.append(f"TR_RELOCATE ping-pong {_fmt_pct(reloc_pingpong_rate)} >= 50% while active routes legal")
        elif reloc_pingpong_rate >= 0.25:
            status = _worst_status(status, "WARN")
            notes.append(f"TR_RELOCATE rate {_fmt_pct(reloc_pingpong_rate)} >= 25% while active routes legal")
    elif n_total >= 5 and overall_reloc_rate is not None:
        if overall_reloc_rate >= 0.60:
            status = _worst_status(status, "FAIL")
            notes.append(f"Overall TR_RELOCATE rate {_fmt_pct(overall_reloc_rate)} >= 60%")
        elif overall_reloc_rate >= 0.35:
            status = _worst_status(status, "WARN")
            notes.append(f"Overall TR_RELOCATE rate {_fmt_pct(overall_reloc_rate)} >= 35%")

    return {
        "subsystem": "SUB_TRADE_ROUTE",
        "sub_id": SUB_TRADE_ROUTE,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "both_active_and_reloc_legal": both_legal,
            "reloc_when_active_legal": reloc_when_active,
            "reloc_pingpong_rate": reloc_pingpong_rate,
            "overall_reloc_rate": overall_reloc_rate,
            "active_route_picks": total_active,
            "internal_route_picks": internal_picks,
            "external_route_picks": external_picks,
        },
        "summary": (
            f"reloc_vs_active={_fmt_pct(reloc_pingpong_rate)} ({reloc_when_active}/{both_legal}), "
            f"overall_reloc={_fmt_pct(overall_reloc_rate)}, active={total_active}"
        ),
        "notes": notes,
    }


def audit_diplomacy(
    bank: DecisionBank,
    probe2_funnels: Sequence[Mapping[str, Any]],
    override_traces: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_DIPLOMACY_PROACTIVE)
    n_nontrivial = 0
    wait_or_reject = 0
    coop_offered = 0
    coop_picked = 0
    hostile_offered = 0
    hostile_picked = 0
    peace_offered = 0
    peace_picked = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        if int(m.sum()) < 2:
            continue
        n_nontrivial += 1
        verbs = bank.cand_verb[idx, m]
        ch_verb = int(bank.cand_verb[idx, int(bank.chosen_idx[idx])])
        if ch_verb == VERB_DIPLO_WAIT_REJECT:
            wait_or_reject += 1
        if np.any(verbs == VERB_DIPLO_COOP_TRADE):
            coop_offered += 1
            if ch_verb == VERB_DIPLO_COOP_TRADE:
                coop_picked += 1
        if np.any(verbs == VERB_DIPLO_HOSTILE):
            hostile_offered += 1
            if ch_verb == VERB_DIPLO_HOSTILE:
                hostile_picked += 1
        if np.any(verbs == VERB_DIPLO_PEACE_ACCEPT):
            peace_offered += 1
            if ch_verb == VERB_DIPLO_PEACE_ACCEPT:
                peace_picked += 1

    # Probe 2 & override trace check for CvDealAI::GetDealValue == INT_MAX kills
    int_max_kills = 0
    p2_legal = 0
    p2_survived = 0
    for f in probe2_funnels:
        if int(f.get("legal", 0) or 0) == 1:
            p2_legal += 1
        if str(f.get("drop_reason", "")) == "survived_as_sell":
            p2_survived += 1
        for k, v in f.items():
            if "val" in k and isinstance(v, (int, float)) and abs(int(v)) >= INT_MAX_SENTINEL - 1:
                int_max_kills += 1
                break
    for ov in override_traces:
        sub_val = ov.get("sub_id", -1)
        is_dip = (sub_val == SUB_DIPLOMACY_PROACTIVE) or (str(sub_val) == "SUB_DIPLOMACY_PROACTIVE")
        if is_dip and "int_max" in str(ov.get("override_reason", "")).lower():
            int_max_kills += 1

    wait_rate = _safe_rate(wait_or_reject, n_nontrivial)
    coop_rate = _safe_rate(coop_picked, coop_offered)
    peace_rate = _safe_rate(peace_picked, peace_offered)
    hostile_rate = _safe_rate(hostile_picked, hostile_offered)

    status = "PASS"
    notes: List[str] = []
    if int_max_kills > 0:
        status = _worst_status(status, "FAIL")
        notes.append(f"CvDealAI::GetDealValue==INT_MAX killed {int_max_kills} deal evaluations")
    if n_nontrivial >= 5 and wait_rate is not None:
        if wait_rate >= 0.90:
            status = _worst_status(status, "FAIL")
            notes.append(f"Diplo wait/reject rate {_fmt_pct(wait_rate)} >= 90%")
        elif wait_rate >= 0.75:
            status = _worst_status(status, "WARN")
            notes.append(f"Diplo wait/reject rate {_fmt_pct(wait_rate)} >= 75%")
    if coop_offered >= 5 and coop_rate is not None:
        if coop_rate < 0.05:
            status = _worst_status(status, "FAIL")
            notes.append(f"Coop/Luxury/DoF/RA pick rate {_fmt_pct(coop_rate)} < 5% ({coop_picked}/{coop_offered})")
        elif coop_rate < 0.15:
            status = _worst_status(status, "WARN")
            notes.append(f"Coop/Luxury/DoF/RA pick rate {_fmt_pct(coop_rate)} < 15%")

    return {
        "subsystem": "SUB_DIPLOMACY_PROACTIVE",
        "sub_id": SUB_DIPLOMACY_PROACTIVE,
        "status": status,
        "n_decisions": n_nontrivial,
        "metrics": {
            "wait_or_reject_count": wait_or_reject,
            "wait_or_reject_rate": wait_rate,
            "coop_offered": coop_offered,
            "coop_picked": coop_picked,
            "coop_pick_rate": coop_rate,
            "peace_offered": peace_offered,
            "peace_picked": peace_picked,
            "peace_pick_rate": peace_rate,
            "hostile_offered": hostile_offered,
            "hostile_picked": hostile_picked,
            "hostile_pick_rate": hostile_rate,
            "probe2_legal": p2_legal,
            "probe2_survived": p2_survived,
            "int_max_kills": int_max_kills,
        },
        "summary": (
            f"wait={_fmt_pct(wait_rate)}, coop={_fmt_pct(coop_rate)} ({coop_picked}/{coop_offered}), "
            f"int_max_kills={int_max_kills}"
        ),
        "notes": notes,
    }


def audit_city_production(
    bank: DecisionBank,
    eval_games: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_CITY_PRODUCTION)
    n_total = int(rows.size)
    space_offered = 0
    space_picked = 0
    process_picks = 0
    process_legal_with_alt = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        cf = bank.cand_feat[idx, m]
        ch = int(bank.chosen_idx[idx])
        ch_verb = int(bank.cand_verb[idx, ch])
        ch_f12 = float(bank.cand_feat[idx, ch, 12])

        # Apollo Program (ORDER_CREATE=verb 6, feat[12]>0.75) or Spaceship Part (ORDER_TRAIN=verb 4, feat[12]>0.75)
        is_space_cand = ((verbs == VERB_PROD_TRAIN) | (verbs == VERB_PROD_CREATE)) & (cf[:, 12] > 0.75)
        if np.any(is_space_cand):
            space_offered += 1
            if ch_verb in (VERB_PROD_TRAIN, VERB_PROD_CREATE) and ch_f12 > 0.75:
                space_picked += 1

        has_proc = bool(np.any(verbs == VERB_PROD_MAINTAIN))
        has_non_proc = bool(np.any(verbs != VERB_PROD_MAINTAIN))
        if has_proc and has_non_proc:
            process_legal_with_alt += 1
            if ch_verb == VERB_PROD_MAINTAIN:
                process_picks += 1

    # Aggregate eval_games.jsonl Apollo / SS parts telemetry
    eg_apollo_off = sum(int(g.get("apollo_offered", 0) or 0) for g in eval_games)
    eg_apollo_pick = sum(int(g.get("apollo_picked", 0) or 0) for g in eval_games)
    eg_ss_off = sum(int(g.get("ss_parts_offered", 0) or 0) for g in eval_games)
    eg_ss_pick = sum(int(g.get("ss_parts_picked", 0) or 0) for g in eval_games)
    eg_ss_added = sum(int(g.get("ss_parts_added", 0) or 0) for g in eval_games)

    space_pick_rate = _safe_rate(space_picked, space_offered)
    space_ignore_rate = (1.0 - space_pick_rate) if space_pick_rate is not None else None
    proc_rate = _safe_rate(process_picks, process_legal_with_alt)
    eg_apollo_rate = _safe_rate(eg_apollo_pick, eg_apollo_off)
    eg_ss_rate = _safe_rate(eg_ss_pick, eg_ss_off)

    status = "PASS"
    notes: List[str] = []
    if space_offered >= 3 and space_pick_rate is not None:
        if space_pick_rate < 0.20:
            status = _worst_status(status, "FAIL")
            notes.append(f"Space/Apollo pick rate {_fmt_pct(space_pick_rate)} < 20% ({space_picked}/{space_offered})")
        elif space_pick_rate < 0.50:
            status = _worst_status(status, "WARN")
            notes.append(f"Space/Apollo pick rate {_fmt_pct(space_pick_rate)} < 50%")
    if eg_apollo_off >= 3 and eg_apollo_rate is not None:
        if eg_apollo_pick == 0 or (eg_apollo_off >= 10 and eg_apollo_rate < 0.05):
            status = _worst_status(status, "FAIL")
            notes.append(f"eval_games Apollo pick rate {_fmt_pct(eg_apollo_rate)} ({eg_apollo_pick}/{eg_apollo_off})")
        elif eg_apollo_off >= 10 and eg_apollo_rate < 0.15:
            status = _worst_status(status, "WARN")
            notes.append(f"eval_games Apollo pick rate {_fmt_pct(eg_apollo_rate)} ({eg_apollo_pick}/{eg_apollo_off})")
    if eg_ss_off >= 3 and eg_ss_rate is not None:
        if eg_ss_pick == 0 or (eg_ss_off >= 10 and eg_ss_rate < 0.05):
            status = _worst_status(status, "FAIL")
            notes.append(f"eval_games SS part pick rate {_fmt_pct(eg_ss_rate)} ({eg_ss_pick}/{eg_ss_off})")
        elif eg_ss_off >= 10 and eg_ss_rate < 0.15:
            status = _worst_status(status, "WARN")
            notes.append(f"eval_games SS part pick rate {_fmt_pct(eg_ss_rate)} ({eg_ss_pick}/{eg_ss_off})")
    if process_legal_with_alt >= 10 and proc_rate is not None and proc_rate > 0.35:
        status = _worst_status(status, "WARN")
        notes.append(f"Process fallback rate {_fmt_pct(proc_rate)} > 35%")

    return {
        "subsystem": "SUB_CITY_PRODUCTION",
        "sub_id": SUB_CITY_PRODUCTION,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "space_offered": space_offered,
            "space_picked": space_picked,
            "space_pick_rate": space_pick_rate,
            "space_ignore_rate": space_ignore_rate,
            "process_fallback_rate": proc_rate,
            "eval_apollo_offered": eg_apollo_off,
            "eval_apollo_picked": eg_apollo_pick,
            "eval_apollo_pick_rate": eg_apollo_rate,
            "eval_ss_offered": eg_ss_off,
            "eval_ss_picked": eg_ss_pick,
            "eval_ss_pick_rate": eg_ss_rate,
            "eval_ss_parts_added": eg_ss_added,
        },
        "summary": (
            f"space_pick={_fmt_pct(space_pick_rate)} ({space_picked}/{space_offered}), "
            f"eval_apollo={eg_apollo_pick}/{eg_apollo_off}, eval_ss={eg_ss_pick}/{eg_ss_off}"
        ),
        "notes": notes,
    }


def audit_research(
    bank: DecisionBank,
    eval_games: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_RESEARCH)
    n_total = int(rows.size)
    era_lags: List[float] = []
    deep_lag_cases = 0
    higher_era_legal_cases = 0
    sci_offered = 0
    sci_picked = 0
    space_tech_offered = 0
    space_tech_picked = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        cf = bank.cand_feat[idx, m]
        ch = int(bank.chosen_idx[idx])
        ch_cf = bank.cand_feat[idx, ch]

        # feat[8] = tech_era / 7.0; world_feat[0, 1] = empire_era / 7.0
        cand_eras = cf[:, 8] * 7.0
        ch_era = float(ch_cf[8]) * 7.0
        if bank.world_feat is not None:
            emp_era = float(bank.world_feat[idx, WORLD_SLOT_EMP, 1]) * 7.0
        else:
            emp_era = float(np.max(cand_eras))

        max_legal_era = float(np.max(cand_eras))
        if max_legal_era >= emp_era - 0.5:
            higher_era_legal_cases += 1
            lag = max(0.0, emp_era - ch_era)
            era_lags.append(lag)
            if lag >= 1.75:
                deep_lag_cases += 1

        if np.any(cf[:, 9] > 0.5):
            sci_offered += 1
            if float(ch_cf[9]) > 0.5:
                sci_picked += 1
        if np.any(cf[:, 13] > 0.5):
            space_tech_offered += 1
            if float(ch_cf[13]) > 0.5:
                space_tech_picked += 1

    mean_era_lag = float(np.mean(era_lags)) if era_lags else None
    deep_era_lag_rate = _safe_rate(deep_lag_cases, higher_era_legal_cases)
    sci_tech_rate = _safe_rate(sci_picked, sci_offered)
    space_tech_rate = _safe_rate(space_tech_picked, space_tech_offered)

    t200_scis = [float(g["t200_sci"]) for g in eval_games if g.get("t200_sci") is not None and g.get("rc", 0) == 0]
    mean_t200_sci = float(np.mean(t200_scis)) if t200_scis else None
    rocketry_hits = sum(1 for g in eval_games if g.get("rocketry_turn") is not None and g.get("rc", 0) == 0)

    status = "PASS"
    notes: List[str] = []
    if higher_era_legal_cases >= 5 and deep_era_lag_rate is not None:
        if deep_era_lag_rate >= 0.45:
            status = _worst_status(status, "FAIL")
            notes.append(f"Deep era-lag (>=2 eras behind) {_fmt_pct(deep_era_lag_rate)} >= 45%")
        elif deep_era_lag_rate >= 0.25 or (mean_era_lag is not None and mean_era_lag >= 1.25):
            status = _worst_status(status, "WARN")
            notes.append(f"Elevated era-lag (mean={mean_era_lag:.2f}, deep={_fmt_pct(deep_era_lag_rate)})")
    if space_tech_offered >= 3 and space_tech_rate is not None and space_tech_rate == 0.0:
        status = _worst_status(status, "FAIL")
        notes.append(f"Spaceship tech ignored 0/{space_tech_offered}")
    if len(t200_scis) >= 3 and mean_t200_sci is not None:
        if mean_t200_sci < 40.0:
            status = _worst_status(status, "FAIL")
            notes.append(f"Mean T200 Science {mean_t200_sci:.1f} < 40")
        elif mean_t200_sci < 90.0:
            status = _worst_status(status, "WARN")
            notes.append(f"Mean T200 Science {mean_t200_sci:.1f} < 90")

    return {
        "subsystem": "SUB_RESEARCH",
        "sub_id": SUB_RESEARCH,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "mean_era_lag": round(mean_era_lag, 3) if mean_era_lag is not None else None,
            "deep_era_lag_rate": deep_era_lag_rate,
            "sci_tech_pick_rate": sci_tech_rate,
            "space_tech_offered": space_tech_offered,
            "space_tech_pick_rate": space_tech_rate,
            "eval_mean_t200_sci": round(mean_t200_sci, 2) if mean_t200_sci is not None else None,
            "eval_rocketry_games": rocketry_hits,
        },
        "summary": (
            f"era_lag={f'{mean_era_lag:.2f}' if mean_era_lag is not None else 'n/a'} "
            f"(deep={_fmt_pct(deep_era_lag_rate)}), sci_tech={_fmt_pct(sci_tech_rate)}, "
            f"t200_sci={f'{mean_t200_sci:.1f}' if mean_t200_sci is not None else 'n/a'}"
        ),
        "notes": notes,
    }


def audit_settler_worker(
    bank: DecisionBank,
    eval_games: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_SETTLER_WORKER)
    n_total = int(rows.size)
    active_legal = 0
    wait_when_active = 0
    work_or_found_legal = 0
    work_or_found_picked = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        ch_verb = int(bank.cand_verb[idx, int(bank.chosen_idx[idx])])
        has_active = bool(np.any((verbs == VERB_SW_WORK_OR_FOUND) | (verbs == VERB_SW_MOVE)))
        if has_active:
            active_legal += 1
            if ch_verb == VERB_SW_WAIT:
                wait_when_active += 1
        if np.any(verbs == VERB_SW_WORK_OR_FOUND):
            work_or_found_legal += 1
            if ch_verb == VERB_SW_WORK_OR_FOUND:
                work_or_found_picked += 1

    wait_rate = _safe_rate(wait_when_active, active_legal)
    work_found_rate = _safe_rate(work_or_found_picked, work_or_found_legal)

    t100_cities = [float(g["t100_cities"]) for g in eval_games if g.get("t100_cities") is not None and g.get("rc", 0) == 0]
    t100_workers = [float(g["t100_workers"]) for g in eval_games if g.get("t100_workers") is not None and g.get("rc", 0) == 0]
    mean_c = float(np.mean(t100_cities)) if t100_cities else None
    mean_w = float(np.mean(t100_workers)) if t100_workers else None

    status = "PASS"
    notes: List[str] = []
    if active_legal >= 5 and wait_rate is not None:
        if wait_rate >= 0.50:
            status = _worst_status(status, "FAIL")
            notes.append(f"Settler/Worker wait rate {_fmt_pct(wait_rate)} >= 50%")
        elif wait_rate >= 0.25:
            status = _worst_status(status, "WARN")
            notes.append(f"Settler/Worker wait rate {_fmt_pct(wait_rate)} >= 25%")
    if work_or_found_legal >= 5 and work_found_rate is not None:
        if work_found_rate < 0.15:
            status = _worst_status(status, "FAIL")
            notes.append(f"Build/Found execution rate {_fmt_pct(work_found_rate)} < 15%")
        elif work_found_rate < 0.35:
            status = _worst_status(status, "WARN")
            notes.append(f"Build/Found execution rate {_fmt_pct(work_found_rate)} < 35%")
    if len(t100_cities) >= 3 and mean_c is not None and mean_c < 2.0:
        status = _worst_status(status, "FAIL")
        notes.append(f"Mean T100 cities {mean_c:.2f} < 2.0")
    if len(t100_workers) >= 3 and mean_w is not None and mean_w < 1.5:
        status = _worst_status(status, "WARN")
        notes.append(f"Mean T100 workers {mean_w:.2f} < 1.5")

    return {
        "subsystem": "SUB_SETTLER_WORKER",
        "sub_id": SUB_SETTLER_WORKER,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "active_legal_decisions": active_legal,
            "wait_when_active_rate": wait_rate,
            "work_or_found_legal": work_or_found_legal,
            "work_or_found_rate": work_found_rate,
            "eval_mean_t100_cities": round(mean_c, 2) if mean_c is not None else None,
            "eval_mean_t100_workers": round(mean_w, 2) if mean_w is not None else None,
        },
        "summary": (
            f"wait={_fmt_pct(wait_rate)}, work/found={_fmt_pct(work_found_rate)}, "
            f"T100_C/W={f'{mean_c:.1f}' if mean_c is not None else 'n/a'}/"
            f"{f'{mean_w:.1f}' if mean_w is not None else 'n/a'}"
        ),
        "notes": notes,
    }


def audit_unit_and_city_combat(bank: DecisionBank) -> Dict[str, Any]:
    u_rows = _valid_decision_rows(bank, SUB_UNIT_ORDER)
    c_rows = _valid_decision_rows(bank, SUB_CITY_COMBAT)

    active_unit_legal = 0
    unit_skip_count = 0
    attack_legal = 0
    attack_picked = 0

    for idx in u_rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        ch_verb = int(bank.cand_verb[idx, int(bank.chosen_idx[idx])])
        has_atk = bool(np.any(np.isin(verbs, VERB_UNIT_ATTACK)))
        has_move = bool(np.any(verbs == VERB_UNIT_MOVE))
        if has_atk or has_move:
            active_unit_legal += 1
            if ch_verb == VERB_UNIT_SKIP:
                unit_skip_count += 1
        if has_atk:
            attack_legal += 1
            if ch_verb in VERB_UNIT_ATTACK:
                attack_picked += 1

    city_fire_legal = 0
    city_fire_picked = 0
    city_verb18_mislabeled = 0
    for idx in c_rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        cf = bank.cand_feat[idx, m]
        ch_verb = int(bank.cand_verb[idx, int(bank.chosen_idx[idx])])
        if np.any(np.isin(verbs, VERB_CITY_COMBAT_FIRE)):
            city_fire_legal += 1
            if ch_verb in VERB_CITY_COMBAT_FIRE:
                city_fire_picked += 1
        # Detect CivFullControlNet.h:3521 bug: feat[8] (isKill) > 0.5 yet verb != 18
        mislabeled = (cf[:, 8] > 0.5) & (verbs != 18)
        city_verb18_mislabeled += int(np.sum(mislabeled))

    unit_skip_rate = _safe_rate(unit_skip_count, active_unit_legal)
    attack_rate = _safe_rate(attack_picked, attack_legal)
    city_fire_rate = _safe_rate(city_fire_picked, city_fire_legal)

    status = "PASS"
    notes: List[str] = []
    if active_unit_legal >= 10 and unit_skip_rate is not None:
        if unit_skip_rate >= 0.45:
            status = _worst_status(status, "FAIL")
            notes.append(f"Unit skip rate {_fmt_pct(unit_skip_rate)} >= 45% when attack/move legal")
        elif unit_skip_rate >= 0.25:
            status = _worst_status(status, "WARN")
            notes.append(f"Unit skip rate {_fmt_pct(unit_skip_rate)} >= 25%")
    if attack_legal >= 10 and attack_rate is not None:
        if attack_rate < 0.15:
            status = _worst_status(status, "FAIL")
            notes.append(f"Combat attack execution {_fmt_pct(attack_rate)} < 15%")
        elif attack_rate < 0.35:
            status = _worst_status(status, "WARN")
            notes.append(f"Combat attack execution {_fmt_pct(attack_rate)} < 35%")
    if city_fire_legal >= 5 and city_fire_rate is not None and city_fire_rate < 0.50:
        status = _worst_status(status, "FAIL")
        notes.append(f"City combat fire rate {_fmt_pct(city_fire_rate)} < 50%")
    if city_verb18_mislabeled > 0:
        status = _worst_status(status, "WARN")
        notes.append(f"SUB_CITY_COMBAT verb-18 feat[11]/feat[8] bug hit {city_verb18_mislabeled} kill targets")

    return {
        "subsystem": "SUB_UNIT_ORDER / SUB_CITY_COMBAT",
        "sub_id": SUB_UNIT_ORDER,
        "status": status,
        "n_decisions": int(u_rows.size + c_rows.size),
        "metrics": {
            "unit_active_legal": active_unit_legal,
            "unit_skip_rate": unit_skip_rate,
            "attack_legal": attack_legal,
            "attack_execution_rate": attack_rate,
            "city_fire_legal": city_fire_legal,
            "city_fire_rate": city_fire_rate,
            "city_verb18_mislabeled_kills": city_verb18_mislabeled,
        },
        "summary": (
            f"unit_skip={_fmt_pct(unit_skip_rate)}, atk={_fmt_pct(attack_rate)}, "
            f"city_fire={_fmt_pct(city_fire_rate)}, verb18_bug={city_verb18_mislabeled}"
        ),
        "notes": notes,
    }


def audit_great_people(bank: DecisionBank) -> Dict[str, Any]:
    rows = _valid_decision_rows(bank, SUB_GREAT_PEOPLE)
    n_total = int(rows.size)
    actionable = 0
    gp_skip_when_actionable = 0
    gp_use_count = 0

    for idx in rows:
        m = bank.cand_mask[idx]
        verbs = bank.cand_verb[idx, m]
        ch_verb = int(bank.cand_verb[idx, int(bank.chosen_idx[idx])])
        has_use = bool(np.any((verbs == VERB_GP_ACTIVE) | (verbs == VERB_GP_BUILD_IMP)))
        if has_use:
            actionable += 1
            if ch_verb == VERB_GP_SKIP:
                gp_skip_when_actionable += 1
            elif ch_verb in (VERB_GP_ACTIVE, VERB_GP_BUILD_IMP):
                gp_use_count += 1

    gp_skip_rate = _safe_rate(gp_skip_when_actionable, actionable)
    gp_use_rate = _safe_rate(gp_use_count, actionable)

    status = "PASS"
    notes: List[str] = []
    if actionable >= 3 and gp_skip_rate is not None:
        if gp_skip_rate >= 0.60:
            status = _worst_status(status, "FAIL")
            notes.append(f"GP skip rate {_fmt_pct(gp_skip_rate)} >= 60% when active/improvement legal")
        elif gp_skip_rate >= 0.30:
            status = _worst_status(status, "WARN")
            notes.append(f"GP skip rate {_fmt_pct(gp_skip_rate)} >= 30%")

    return {
        "subsystem": "SUB_GREAT_PEOPLE",
        "sub_id": SUB_GREAT_PEOPLE,
        "status": status,
        "n_decisions": n_total,
        "metrics": {
            "actionable_gp_decisions": actionable,
            "gp_skip_rate": gp_skip_rate,
            "gp_use_rate": gp_use_rate,
        },
        "summary": f"gp_skip={_fmt_pct(gp_skip_rate)}, gp_use={_fmt_pct(gp_use_rate)} ({gp_use_count}/{actionable})",
        "notes": notes,
    }


def audit_override_integrity(
    override_traces: Sequence[Mapping[str, Any]],
    eval_games: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    total_traced = len(override_traces)
    override_count = 0
    rejected_count = 0
    legacy_override_count = 0
    reason_counter: collections.Counter[str] = collections.Counter()
    by_sub_counter: collections.Counter[str] = collections.Counter()

    legacy_tokens = (
        "fixd",
        "legacy",
        "cp_leak",
        "cp_",
        "bootstrap",
        "sentinel",
        "emergencyinterrupt",
        "safesteptoward",
        "sweep",
        "truncate",
    )

    for rec in override_traces:
        executed = bool(rec.get("executed", True))
        ob = str(rec.get("overridden_by", "") or "").strip()
        reason = str(rec.get("override_reason", "") or "").strip()
        raw_sub = rec.get("sub_id", -1)
        if isinstance(raw_sub, int):
            sub_name = SUBSYSTEM_NAMES.get(raw_sub, f"SUB_{raw_sub}")
        else:
            sub_name = str(raw_sub)

        is_mismatch = (not executed) or bool(ob)
        if not executed:
            rejected_count += 1
        if is_mismatch:
            override_count += 1
            by_sub_counter[sub_name] += 1
            key = f"{sub_name}|{ob or 'unexecuted'}|{reason or 'unspecified'}"
            reason_counter[key] += 1
            low = f"{ob} {reason}".lower()
            if any(tok in low for tok in legacy_tokens):
                legacy_override_count += 1

    valid_games = [g for g in eval_games if g.get("rc", 0) == 0]
    cp_leak_total = sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in valid_games)
    missing_audit_games = sum(1 for g in valid_games if int(g.get("cp_leak", 0) or 0) < 0)
    unhandled_total = sum(max(0, int(g.get("unhandled", 0) or 0)) for g in valid_games)

    if cp_leak_total > 0:
        legacy_override_count += cp_leak_total
        reason_counter["EVAL_GAMES|cp_leak|non_zero_cp_leak"] += cp_leak_total

    override_rate = _safe_rate(override_count, total_traced)
    top_reasons = [
        {"reason": k, "count": int(v)} for k, v in reason_counter.most_common(10)
    ]

    status = "PASS"
    notes: List[str] = []
    if cp_leak_total > 0 or missing_audit_games > 0:
        status = _worst_status(status, "FAIL")
        notes.append(f"eval_games cp_leak={cp_leak_total}, missing_audit={missing_audit_games}")
    if legacy_override_count > 0:
        status = _worst_status(status, "FAIL")
        notes.append(f"Legacy/engine overrides detected: {legacy_override_count}")
    elif total_traced > 0 and override_rate is not None and override_rate > 0.05:
        status = _worst_status(status, "FAIL")
        notes.append(f"Override mismatch rate {_fmt_pct(override_rate)} > 5%")
    elif override_count > 0 or unhandled_total > 0:
        status = _worst_status(status, "WARN")
        notes.append(f"overrides={override_count}, unhandled={unhandled_total}")

    return {
        "subsystem": "NEURAL_OVERRIDE_INTEGRITY",
        "sub_id": -1,
        "status": status,
        "n_decisions": total_traced + len(valid_games),
        "metrics": {
            "total_traced": total_traced,
            "override_mismatch_count": override_count,
            "override_mismatch_rate": override_rate,
            "rejected_count": rejected_count,
            "legacy_override_count": legacy_override_count,
            "eval_games_checked": len(valid_games),
            "cp_leak_total": cp_leak_total,
            "missing_audit_games": missing_audit_games,
            "unhandled_total": unhandled_total,
            "overrides_by_subsystem": dict(by_sub_counter),
            "top_override_reasons": top_reasons,
        },
        "summary": (
            f"legacy_ov={legacy_override_count}, mismatch={override_count}/{total_traced}, "
            f"cp_leak={cp_leak_total}, unhandled={unhandled_total}"
        ),
        "notes": notes,
    }


# ============================================================================
# Top-Level Audit Orchestrator & Renderers
# ============================================================================

def run_subsystem_audit(
    *,
    bank: Optional[DecisionBank] = None,
    eval_games: Sequence[Mapping[str, Any]] = (),
    override_traces: Sequence[Mapping[str, Any]] = (),
    probe1_traces: Sequence[Mapping[str, Any]] = (),
    probe2_funnels: Sequence[Mapping[str, Any]] = (),
    sources: Sequence[str] = (),
) -> Dict[str, Any]:
    eff_bank = bank if bank is not None else DecisionBank.empty()
    checks = [
        audit_city_citizens(eff_bank, probe1_traces, override_traces),
        audit_trade_route(eff_bank),
        audit_diplomacy(eff_bank, probe2_funnels, override_traces),
        audit_city_production(eff_bank, eval_games),
        audit_research(eff_bank, eval_games),
        audit_settler_worker(eff_bank, eval_games),
        audit_unit_and_city_combat(eff_bank),
        audit_great_people(eff_bank),
        audit_override_integrity(override_traces, eval_games),
    ]
    overall = _worst_status(*(c["status"] for c in checks))
    return {
        "overall_status": overall,
        "sources": list(sources),
        "totals": {
            "bank_decisions": eff_bank.size,
            "eval_games": len(eval_games),
            "override_traces": len(override_traces),
            "probe1_traces": len(probe1_traces),
            "probe2_funnels": len(probe2_funnels),
            "n_fail": sum(1 for c in checks if c["status"] == "FAIL"),
            "n_warn": sum(1 for c in checks if c["status"] == "WARN"),
            "n_pass": sum(1 for c in checks if c["status"] == "PASS"),
        },
        "checks": checks,
        "checks_by_name": {c["subsystem"]: c for c in checks},
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    tot = report["totals"]
    lines = [
        f"## Full-Control Subsystem Audit — Overall: **{report['overall_status']}**",
        (
            f"Bank decisions: `{tot['bank_decisions']}` | Eval games: `{tot['eval_games']}` | "
            f"Override traces: `{tot['override_traces']}` | "
            f"PASS: `{tot['n_pass']}` | WARN: `{tot['n_warn']}` | FAIL: `{tot['n_fail']}`"
        ),
        "",
        "| Subsystem | Status | N | Key Diagnostics | Findings |",
        "|---|:---:|---:|---|---|",
    ]
    for c in report["checks"]:
        notes_str = "; ".join(c["notes"]) if c["notes"] else "OK"
        lines.append(
            f"| `{c['subsystem']}` | **{c['status']}** | {c['n_decisions']} | "
            f"{c['summary']} | {notes_str} |"
        )
    ov_check = report["checks_by_name"].get("NEURAL_OVERRIDE_INTEGRITY", {})
    top_reasons = ov_check.get("metrics", {}).get("top_override_reasons", [])
    if top_reasons:
        lines.append("")
        lines.append("### Top Override / Rejection Reasons")
        lines.append("| Subsystem \\| Overridden By \\| Reason | Count |")
        lines.append("|---|---:|")
        for r in top_reasons:
            lines.append(f"| `{r['reason']}` | {r['count']} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Full-Control 8-Subsystem Invariant & Legacy-Override Diagnostic Auditor"
    )
    ap.add_argument("inputs", nargs="*", help="Auto-detected .npz, .fct1/.fct1.gz, or .jsonl inputs")
    ap.add_argument("--npz", action="append", default=[], help="Decision bank .npz path(s)")
    ap.add_argument("--fct1", action="append", default=[], help="C++ FCT1 binary stream path(s)")
    ap.add_argument("--eval-jsonl", action="append", default=[], help="eval_games.jsonl path(s)")
    ap.add_argument("--trace-jsonl", action="append", default=[], help="Override/probe trace JSONL path(s)")
    ap.add_argument("--json-out", default="", help="Optional output path for JSON report")
    ap.add_argument("--md-out", default="", help="Optional output path for Markdown table")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of Markdown")
    ap.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Return non-zero exit code (2) if overall_status == FAIL",
    )
    args = ap.parse_args(argv)

    npz_paths: List[Path] = [Path(p) for p in args.npz]
    fct1_paths: List[Path] = [Path(p) for p in args.fct1]
    jsonl_paths: List[Path] = [Path(p) for p in args.eval_jsonl] + [Path(p) for p in args.trace_jsonl]

    for raw in args.inputs:
        p = Path(raw)
        low = p.name.lower()
        if low.endswith(".npz"):
            npz_paths.append(p)
        elif low.endswith(".fct1") or low.endswith(".fct1.gz"):
            fct1_paths.append(p)
        elif low.endswith(".jsonl") or low.endswith(".json"):
            jsonl_paths.append(p)
        else:
            ap.error(f"Unrecognized input file type: {p}")

    banks: List[DecisionBank] = []
    sources: List[str] = []
    for p in npz_paths:
        banks.append(load_npz_decision_bank(p))
        sources.append(str(p))
    for p in fct1_paths:
        banks.append(load_fct1_decision_bank(p))
        sources.append(str(p))

    all_jsonl_rows: List[Dict[str, Any]] = []
    for p in jsonl_paths:
        all_jsonl_rows.extend(load_jsonl_records(p))
        sources.append(str(p))

    eval_games, override_traces, probe1_traces, probe2_funnels = partition_jsonl_rows(all_jsonl_rows)
    merged_bank = concat_decision_banks(banks)
    report = run_subsystem_audit(
        bank=merged_bank,
        eval_games=eval_games,
        override_traces=override_traces,
        probe1_traces=probe1_traces,
        probe2_funnels=probe2_funnels,
        sources=sources,
    )

    md_text = render_markdown_report(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md_text + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md_text)

    if args.fail_on_error and report["overall_status"] == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
