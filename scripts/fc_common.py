#!/usr/bin/env python3
"""Shared zero-torch constants, telemetry loaders, and utilities for Civ 5 Full-Control scripts."""
from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ============================================================================
# Canonical C++ Subsystem & Feature Constants (CivFullControlCore.h / Net.h)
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
NAME_TO_SUBSYSTEM: Dict[str, int] = {v: k for k, v in SUBSYSTEM_NAMES.items()}

WORLD_SLOT_EMP = 0
WORLD_SLOT_CIV_TRAIT = 57
CIV_TRAIT_SPEC_SCI_IDX = 3  # CivFullControlNet.h: tf[3] = specSci / 2.0f (Korea = 1.0)
INT_MAX_SENTINEL = 2147483647
MAX_SCORED_CANDS = 64

DIFFICULTY_ALIASES: Dict[str, str] = {
    "settler": "settler",
    "handicap_settler": "settler",
    "chieftain": "chieftain",
    "handicap_chieftain": "chieftain",
    "warlord": "warlord",
    "handicap_warlord": "warlord",
    "prince": "prince",
    "handicap_prince": "prince",
    "king": "king",
    "handicap_king": "king",
    "emperor": "emperor",
    "handicap_emperor": "emperor",
    "immortal": "immortal",
    "handicap_immortal": "immortal",
    "deity": "deity",
    "handicap_deity": "deity",
}

# Exact FCT1 binary stream structs (CivFullControlNet.h / FCT1Recorder)
_FCT1_MAGIC = 0x31544346  # 'FCT1'
_FCT1_VERSION = 1
_FCT1_HDR = struct.Struct("<6I")
_FCT1_FTYPE = struct.Struct("<I")
_FCT1_WMETA = struct.Struct("<Iii2h4B")
_FCT1_DMETA = struct.Struct("<2i4BI4h2f")


# ============================================================================
# General Helpers
# ============================================================================

def normalize_sub_id(raw: Any) -> int:
    """Normalize an int or string subsystem identifier to its canonical 0..14 ID (or -1)."""
    if isinstance(raw, bool):
        return -1
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if not s:
        return -1
    if s.lstrip("-").isdigit():
        return int(s)
    up = s.upper()
    if up in NAME_TO_SUBSYSTEM:
        return NAME_TO_SUBSYSTEM[up]
    if not up.startswith("SUB_") and f"SUB_{up}" in NAME_TO_SUBSYSTEM:
        return NAME_TO_SUBSYSTEM[f"SUB_{up}"]
    return -1


def normalize_difficulty(raw: Any, *, default: str = "unknown") -> str:
    """Normalize a Civ 5 difficulty/handicap name to canonical lowercase (e.g. 'deity')."""
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if not s:
        return default
    if s in DIFFICULTY_ALIASES:
        return DIFFICULTY_ALIASES[s]
    if s.startswith("handicap_"):
        stripped = s[len("handicap_"):]
        if stripped in DIFFICULTY_ALIASES:
            return DIFFICULTY_ALIASES[stripped]
    return s


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string with 'Z' suffix."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    """Load dict records from a JSONL file (skipping blank or malformed lines)."""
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
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        rows.append(item)
    return rows


def partition_jsonl_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Partition JSONL rows into (eval_games, override_traces, funnel_events, probe1_traces, probe2_funnels)."""
    eval_games: List[Dict[str, Any]] = []
    override_traces: List[Dict[str, Any]] = []
    funnel_events: List[Dict[str, Any]] = []
    probe1_traces: List[Dict[str, Any]] = []
    probe2_funnels: List[Dict[str, Any]] = []

    for r in rows:
        d = dict(r)
        rtype = str(d.get("type", "") or "").strip().lower()
        if rtype == "probe1_trace":
            probe1_traces.append(d)
        elif rtype == "probe2_funnel":
            probe2_funnels.append(d)
        elif rtype in ("funnel_event", "action_funnel", "decision_funnel") or (
            "legal_count" in d and "shown_count" in d
        ):
            funnel_events.append(d)
        elif "overridden_by" in d or "override_reason" in d or "requested_verb" in d:
            override_traces.append(d)
        elif "deferred_or_interrupted" in d and "command" in d:
            deferred = str(d.get("deferred_or_interrupted", "") or "")
            executed = bool(d.get("executed", True))
            override_traces.append(
                {
                    "turn": int(d.get("turn", 0)),
                    "seat": int(d.get("seat", 0)),
                    "sub_id": normalize_sub_id(d.get("sub_id", d.get("subsystem", -1))),
                    "requested_verb": -1,
                    "requested_id": d.get("command", ""),
                    "executed": executed,
                    "audit_accepted": bool(d.get("audit_accepted", True)),
                    "overridden_by": "CommandTraceInterrupt" if (deferred or not executed) else "",
                    "override_reason": deferred or ("not_executed" if not executed else ""),
                    "state_delta": {},
                }
            )
        elif (
            "cp_leak" in d
            or "official_win" in d
            or "non_time_win" in d
            or "apollo_offered" in d
            or "t100_cities" in d
        ):
            eval_games.append(d)
    return eval_games, override_traces, funnel_events, probe1_traces, probe2_funnels


# ============================================================================
# Unified In-Memory Decision Bank (.npz and .fct1/.fct1.gz, zero PyTorch)
# ============================================================================

@dataclass
class DecisionBank:
    """Normalized in-memory decision bank (pure NumPy, zero PyTorch dependency)."""

    sub_id: np.ndarray                         # [N] int64
    cand_feat: np.ndarray                      # [N, K, 16] float32
    cand_verb: np.ndarray                      # [N, K] int64
    cand_mask: np.ndarray                      # [N, K] bool
    chosen_idx: np.ndarray                     # [N] int64
    world_feat: Optional[np.ndarray] = None    # [N, 64, 24] float32
    turn: Optional[np.ndarray] = None          # [N] int64
    raw_k: Optional[np.ndarray] = None         # [N] int64 (optional pre-truncation legal K)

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
            raw_k=np.zeros((0,), dtype=np.int64),
        )


def pad_last_k(arr: np.ndarray, target_k: int, fill_value: Any = 0) -> np.ndarray:
    """Pad or truncate axis 1 (candidate width K) of a bank array to `target_k`."""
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
    """Concatenate multiple DecisionBanks along axis 0, aligning candidate width K."""
    non_empty = [b for b in banks if b.size > 0]
    if not non_empty:
        return DecisionBank.empty()
    max_k = max(int(b.cand_mask.shape[1]) for b in non_empty)
    has_wf = all(b.world_feat is not None for b in non_empty)
    has_turn = all(b.turn is not None for b in non_empty)
    has_raw_k = all(b.raw_k is not None for b in non_empty)
    return DecisionBank(
        sub_id=np.concatenate([b.sub_id for b in non_empty], axis=0),
        cand_feat=np.concatenate([pad_last_k(b.cand_feat, max_k, 0.0) for b in non_empty], axis=0),
        cand_verb=np.concatenate([pad_last_k(b.cand_verb, max_k, 0) for b in non_empty], axis=0),
        cand_mask=np.concatenate([pad_last_k(b.cand_mask, max_k, False) for b in non_empty], axis=0),
        chosen_idx=np.concatenate([b.chosen_idx for b in non_empty], axis=0),
        world_feat=np.concatenate([b.world_feat for b in non_empty], axis=0) if has_wf else None,  # type: ignore[arg-type]
        turn=np.concatenate([b.turn for b in non_empty], axis=0) if has_turn else None,  # type: ignore[arg-type]
        raw_k=np.concatenate([b.raw_k for b in non_empty], axis=0) if has_raw_k else None,  # type: ignore[arg-type]
    )


def load_npz_decision_bank(path: Path) -> DecisionBank:
    """Load a `.npz` decision bank into a normalized `DecisionBank`."""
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

        if "raw_k" in files:
            raw_k: Optional[np.ndarray] = np.asarray(z["raw_k"], dtype=np.int64)
        elif "legal_k" in files:
            raw_k = np.asarray(z["legal_k"], dtype=np.int64)
        else:
            raw_k = None

    return DecisionBank(
        sub_id=sub_id,
        cand_feat=cand_feat,
        cand_verb=cand_verb,
        cand_mask=cand_mask,
        chosen_idx=chosen_idx,
        world_feat=world_feat,
        turn=turn,
        raw_k=raw_k,
    )


def load_fct1_decision_bank(path: Path, *, seat: Optional[int] = None) -> DecisionBank:
    """Fast zero-torch streaming parser for `.fct1` / `.fct1.gz` telemetry files.

    Matches `CivFCNet::FCT1Recorder` binary layout exactly (supports FP16 and FP32).
    When `seat` is None, decisions from all seats are included.
    """
    raw = gzip.open(path, "rb").read() if str(path).lower().endswith(".gz") else path.read_bytes()
    n_bytes = len(raw)
    if n_bytes < 24:
        return DecisionBank.empty()

    magic, ver, dw, dc, fdtype, _res = _FCT1_HDR.unpack_from(raw, 0)
    if magic != _FCT1_MAGIC or ver != _FCT1_VERSION:
        return DecisionBank.empty()
    is_fp16 = int(fdtype) == 1
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    dw = int(dw) if int(dw) > 0 else 24
    dc = int(dc) if int(dc) > 0 else 16

    pos = _FCT1_HDR.size
    worlds: Dict[Tuple[int, int], np.ndarray] = {}
    sub_ids: List[int] = []
    turns: List[int] = []
    chosen_idxs: List[int] = []
    cand_feats_list: List[np.ndarray] = []
    cand_verbs_list: List[np.ndarray] = []
    cand_masks_list: List[np.ndarray] = []
    world_feats_list: List[np.ndarray] = []

    while pos + 4 <= n_bytes:
        (ft,) = _FCT1_FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + _FCT1_WMETA.size + 64 + 64 + 256 + 1024 > n_bytes:
                break
            weid, _t, s_id, _mw, _mh, _wx, _n_act, has_mp, _pad = _FCT1_WMETA.unpack_from(raw, pos)
            pos += _FCT1_WMETA.size
            mask_u8 = np.frombuffer(raw, dtype=np.uint8, count=64, offset=pos + 64)
            mask_bool = mask_u8 != 0
            n_active = int(np.count_nonzero(mask_bool))
            pos += 64 + 64 + 256 + 1024
            feat_bytes = n_active * dw * f_sz
            extra = ((64 + 10) * f_sz) if has_mp else 0
            if pos + feat_bytes + extra > n_bytes:
                break
            wf = np.zeros((64, 24), dtype=np.float32)
            if n_active > 0:
                av = np.frombuffer(raw, dtype=f_dt, count=n_active * dw, offset=pos).astype(np.float32)
                cols = min(dw, 24)
                wf[mask_bool, :cols] = av.reshape(n_active, dw)[:, :cols]
                pos += feat_bytes
            pos += extra
            worlds[(int(s_id), int(weid))] = wf
        elif ft == 2:
            if pos + _FCT1_DMETA.size + 16 * f_sz > n_bytes:
                break
            turn, s_id, sub_id, _ist, _orig, k_cands, weid, _q0, _r0, ch, _pad, _lp, _val = _FCT1_DMETA.unpack_from(
                raw, pos
            )
            pos += _FCT1_DMETA.size + 16 * f_sz
            k = int(k_cands)
            cands_bytes = k * (1 + 1 + 4 + dc * f_sz)
            if pos + cands_bytes > n_bytes:
                break
            c_verb_raw = np.frombuffer(raw, dtype=np.uint8, count=k, offset=pos).astype(np.int64)
            pos += k + k + k * 4
            c_feat_raw = np.frombuffer(raw, dtype=f_dt, count=k * dc, offset=pos).astype(np.float32)
            pos += k * dc * f_sz

            if seat is not None and int(s_id) != int(seat):
                continue
            k_eff = min(k, MAX_SCORED_CANDS)
            cf_row = np.zeros((MAX_SCORED_CANDS, 16), dtype=np.float32)
            cv_row = np.zeros((MAX_SCORED_CANDS,), dtype=np.int64)
            cm_row = np.zeros((MAX_SCORED_CANDS,), dtype=np.bool_)
            if k_eff > 0:
                cols = min(dc, 16)
                cf_row[:k_eff, :cols] = c_feat_raw.reshape(k, dc)[:k_eff, :cols]
                cv_row[:k_eff] = c_verb_raw[:k_eff]
                cm_row[:k_eff] = True
            sub_ids.append(int(sub_id))
            turns.append(int(turn))
            chosen_idxs.append(int(ch))
            cand_feats_list.append(cf_row)
            cand_verbs_list.append(cv_row)
            cand_masks_list.append(cm_row)
            world_feats_list.append(worlds.get((int(s_id), int(weid)), np.zeros((64, 24), dtype=np.float32)))
        elif ft == 3:
            pos += 16
        else:
            break

    if not sub_ids:
        return DecisionBank.empty()
    return DecisionBank(
        sub_id=np.asarray(sub_ids, dtype=np.int64),
        cand_feat=np.stack(cand_feats_list, axis=0),
        cand_verb=np.stack(cand_verbs_list, axis=0),
        cand_mask=np.stack(cand_masks_list, axis=0),
        chosen_idx=np.asarray(chosen_idxs, dtype=np.int64),
        world_feat=np.stack(world_feats_list, axis=0),
        turn=np.asarray(turns, dtype=np.int64),
        raw_k=None,
    )
