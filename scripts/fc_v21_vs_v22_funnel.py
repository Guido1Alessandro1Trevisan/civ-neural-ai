#!/usr/bin/env python3
"""Frozen Arm D `v21` vs `v22` 4-Stage Action Funnel & Paired Turn-0 Validator.

Evaluates the exact same frozen neural weights (e.g., Arm D
`runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc`) on `v21` vs `v22` C++
headless binaries BEFORE launching any new training wave:

  1. Strict SHA256 verification of both binaries (`v21 != v22`) and strict
     identity verification of frozen weights (`v21_weights == v22_weights`).
  2. Exact 4-stage action funnel (`legal -> shown -> selected -> executed`)
     per core subsystem (`SUB_CITY_PRODUCTION`, `SUB_TRADE_ROUTE`,
     `SUB_CITY_CITIZENS`, `SUB_DIPLOMACY_PROACTIVE`, `SUB_CITY_COMBAT`,
     `SUB_GREAT_PEOPLE`) and focused diagnostic slices (`SPACE_APOLLO`,
     `SPACE_SS_PART`, `SCIENTIST_STAFF`, `TR_RELOCATE`, `DIPLO_LUXURY_COOP`,
     `CITY_COMBAT_LETHAL`), explicitly tracking:
       - `truncated_dropped` (`legal -> shown` drop-off from `TruncateCandidatesByPriority`
         or `RivalDealAI_Sentinel` `INT_MAX` pruning)
       - `accepted_true_but_discarded` (silent overrides such as
         `bEmergencyInterrupt` logging `accepted=true` while discarding
         non-military/non-defense neural choices, `FixD_StarvationGuard`
         same-turn specialist stripping, `SafeStepToward` reroutes,
         `NoProgressFinishMoves`, `RunFullControlUnits_Sweep`)
       - `rejected_explicit` (engine `ok=false` rejections)
       - `bootstrap_fallback` (silent `DefaultBootstrapBrain` fallbacks)
       - `cp_leak` (strict zero-leak gate, separated from `forced_probe_actions`)
       - Exact `SUB_GREAT_PEOPLE` SS-part telemetry audit (`GP_SPACESHIP` true adds
         vs `GP_HURRY` World Wonder & `GP_SPACESHIP_TO_CAPITAL` move false positives)
  3. Paired Turn-0 King/Deity validation (reconciling unassisted Official Non-Time
     Win%, Official Time Win%, T360 Cutoffs, Real-Empire `VTS_Rk1%`, paired W-L-D,
     McNemar p-values, paired bootstrap 95% CIs, and Holm-Bonferroni FWER / BH-FDR
     adjustments via `src/civ_ai/civ5/eval/stats_ci.py`).

Modes:
  - `--parse-only`: Offline parsing of existing `.npz`, `.fct1`/`.fct1.gz`,
    `CIV5_FC_TRACE_OVERRIDES=1` / probe JSONLs, `audit.json`, and `eval_games.jsonl`.
  - `--dry-run`: Validates manifest/paths/SHA256/seed hygiene and emits exact
    paired save-replay & Turn-0 execution plans without launching VMs or binaries.
  - `--run-local`: Runs paired save replays and/or paired Turn-0 maps locally on
    both `v21` and `v22`, then parses & compares both arms.
  - `--run-fleet`: Dispatches paired Turn-0 maps across Spot CPU VMs via
    `scripts/fc_eval_fleet.py` (with unconditional VM auto-stop) and/or paired
    save replays, then parses & compares both arms.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.eval import stats_ci  # noqa: E402

# ============================================================================
# Canonical C++ Constants (CivFullControlCore.h / Empire.h / Net.h / Units.h)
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

CORE_SUBSYSTEMS: Tuple[int, ...] = (
    SUB_CITY_PRODUCTION,
    SUB_TRADE_ROUTE,
    SUB_CITY_CITIZENS,
    SUB_DIPLOMACY_PROACTIVE,
    SUB_CITY_COMBAT,
    SUB_GREAT_PEOPLE,
)

CORE_SLICES: Tuple[str, ...] = (
    "SPACE_APOLLO",
    "SPACE_SS_PART",
    "SPACE_COMBINED",
    "SCIENTIST_STAFF",
    "TR_RELOCATE",
    "DIPLO_LUXURY_COOP",
    "CITY_COMBAT_LETHAL",
)

# Canonical verb IDs (CivFullControlNet.h:3503-3623)
VERB_PROD_TRAIN = 4
VERB_PROD_CONSTRUCT = 5
VERB_PROD_CREATE = 6
VERB_PROD_MAINTAIN = 7

VERB_CITY_COMBAT_HOLD = 16
VERB_CITY_COMBAT_STANDARD = 17
VERB_CITY_COMBAT_LETHAL = 18
VERB_CITY_COMBAT_PRIORITY = 19
VERB_CITY_COMBAT_FIRE = (17, 18, 19)

VERB_TR_ACTIVE = (32, 33, 34)
VERB_TR_RELOCATE = 35

VERB_DIPLO_WAIT_REJECT = 48
VERB_DIPLO_PEACE_ACCEPT = 49
VERB_DIPLO_HOSTILE = 50
VERB_DIPLO_COOP_TRADE = 51

VERB_GP_SKIP = 56
VERB_GP_MOVE = 57
VERB_GP_BUILD_IMP = 58
VERB_GP_ACTIVE = 59

WORLD_SLOT_EMP = 0
WORLD_SLOT_CIV_TRAIT = 57
CIV_TRAIT_SPEC_SCI_IDX = 3
INT_MAX_SENTINEL = 2147483647
MAX_SCORED_CANDS = 64

# Sealed certification panel (docs/HYPOTHESIS_BACKLOG_2026_12_07.md)
SEALED_SEED_LO = 900001
SEALED_SEED_HI = 900036

DEFAULT_V21_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2"
DEFAULT_V22_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2"
DEFAULT_ARM_D_WEIGHTS = "runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_SAVE_BANK = "runs/phaseC11_informative_saves/save_bank/save_bank_manifest.json"
DEFAULT_MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

DIFFICULTY_TO_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
}

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Exact FCT1 binary stream structs (CivFullControlNet.h / scripts/fc_eval.py)
_FCT1_MAGIC = 0x31544346  # 'FCT1'
_FCT1_VERSION = 1
_FCT1_HDR = struct.Struct("<6I")
_FCT1_FTYPE = struct.Struct("<I")
_FCT1_WMETA = struct.Struct("<Iii2h4B")
_FCT1_DMETA = struct.Struct("<2i4BI4h2f")


class IntegrityError(RuntimeError):
    """Raised when SHA256, frozen-weight parity, or seed hygiene validation fails."""


# ============================================================================
# Utility Helpers
# ============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_sha256(val: Optional[str]) -> str:
    s = (val or "").strip().lower()
    if not s or s == "auto":
        return ""
    if not _SHA256_RE.match(s):
        raise IntegrityError(f"Invalid SHA256 hex digest: {val!r}")
    return s


def safe_rate(num: int, denom: int) -> Optional[float]:
    if denom <= 0:
        return None
    return float(num) / float(denom)


def fmt_pct(val: Optional[float], signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    sign = "+" if signed else ""
    return f"{val * 100.0:{sign}.1f}%"


def fmt_num(val: Optional[float], decimals: int = 2, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    sign = "+" if signed else ""
    return f"{val:{sign}.{decimals}f}"


def normalize_sub_id(raw: Any) -> int:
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


def check_seed_hygiene(
    seed_start: int,
    n_seeds: int,
    *,
    allow_sealed: bool = False,
) -> Dict[str, Any]:
    seeds = list(range(int(seed_start), int(seed_start) + int(n_seeds)))
    sealed_hits = [s for s in seeds if SEALED_SEED_LO <= s <= SEALED_SEED_HI]
    if sealed_hits and not allow_sealed:
        raise IntegrityError(
            f"Seed hygiene violation: requested seeds intersect SEALED panel "
            f"[{SEALED_SEED_LO}..{SEALED_SEED_HI}]: {sealed_hits[:5]} "
            f"(pass --allow-sealed only for final certification)."
        )
    return {
        "seed_start": int(seed_start),
        "n_seeds": int(n_seeds),
        "seed_end": (int(seed_start) + int(n_seeds) - 1) if n_seeds > 0 else int(seed_start),
        "sealed_overlap": len(sealed_hits),
        "hygiene_ok": len(sealed_hits) == 0 or allow_sealed,
    }


def verify_frozen_ab_integrity(
    *,
    v21_binary: Optional[str] = None,
    v22_binary: Optional[str] = None,
    weights: Optional[str] = None,
    v21_binary_sha256: Optional[str] = None,
    v22_binary_sha256: Optional[str] = None,
    v21_weights_sha256: Optional[str] = None,
    v22_weights_sha256: Optional[str] = None,
    v21_eval_rows: Sequence[Mapping[str, Any]] = (),
    v22_eval_rows: Sequence[Mapping[str, Any]] = (),
    require_files_exist: bool = False,
    allow_identical_binaries: bool = False,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify binary SHA256 distinctness and exact frozen-weights SHA256 identity."""
    errors: List[str] = []
    warnings: List[str] = []

    def _resolve_hash(
        label: str,
        path_str: Optional[str],
        pinned: Optional[str],
        eval_rows: Sequence[Mapping[str, Any]],
        row_keys: Sequence[str],
    ) -> Tuple[str, str]:
        pin = normalize_sha256(pinned)
        actual = ""
        source = "none"
        if path_str:
            p = Path(path_str)
            if p.is_file():
                actual = sha256_file(p)
                source = f"file:{p}"
            elif require_files_exist:
                errors.append(f"Missing required {label} file: {p}")
        if not actual and eval_rows:
            found_hashes = set()
            for r in eval_rows:
                for k in row_keys:
                    hv = str(r.get(k, "") or "").strip().lower()
                    if _SHA256_RE.match(hv):
                        found_hashes.add(hv)
            if len(found_hashes) > 1:
                errors.append(f"Multiple conflicting {label} hashes inside eval_games.jsonl: {sorted(found_hashes)}")
            elif len(found_hashes) == 1:
                actual = next(iter(found_hashes))
                source = "eval_jsonl"
        if pin and actual and pin != actual:
            errors.append(f"{label} SHA256 mismatch: pinned={pin[:16]}... != actual={actual[:16]}... ({source})")
        effective = actual or pin
        if not effective and pin:
            source = "pinned"
        elif pin and not actual:
            source = "pinned"
        return effective, source

    v21_bin_sha, v21_bin_src = _resolve_hash(
        "v21_binary", v21_binary, v21_binary_sha256, v21_eval_rows, ("engine_hash", "binary_sha256")
    )
    v22_bin_sha, v22_bin_src = _resolve_hash(
        "v22_binary", v22_binary, v22_binary_sha256, v22_eval_rows, ("engine_hash", "binary_sha256")
    )

    shared_w_sha = ""
    shared_w_src = "none"
    if weights:
        wp = Path(weights)
        if wp.is_file():
            shared_w_sha = sha256_file(wp)
            shared_w_src = f"file:{wp}"
        elif require_files_exist:
            errors.append(f"Missing required frozen weights file: {wp}")

    v21_w_sha, v21_w_src = _resolve_hash(
        "v21_weights",
        weights if not v21_weights_sha256 else None,
        v21_weights_sha256 or shared_w_sha,
        v21_eval_rows,
        ("weights_sha256", "checkpoint_sha256"),
    )
    v22_w_sha, v22_w_src = _resolve_hash(
        "v22_weights",
        weights if not v22_weights_sha256 else None,
        v22_weights_sha256 or shared_w_sha,
        v22_eval_rows,
        ("weights_sha256", "checkpoint_sha256"),
    )
    if not v21_w_sha and shared_w_sha:
        v21_w_sha, v21_w_src = shared_w_sha, shared_w_src
    if not v22_w_sha and shared_w_sha:
        v22_w_sha, v22_w_src = shared_w_sha, shared_w_src

    # Check frozen weights identity
    weights_identical: Optional[bool] = None
    if v21_w_sha and v22_w_sha:
        weights_identical = (v21_w_sha == v22_w_sha)
        if not weights_identical:
            errors.append(
                f"FROZEN WEIGHTS MISMATCH: v21={v21_w_sha[:16]}... != v22={v22_w_sha[:16]}... "
                f"(v21 vs v22 A/B MUST use identical frozen weights!)"
            )
    elif v21_w_sha or v22_w_sha:
        warnings.append("Only one arm has a recorded weights SHA256; cannot prove frozen-weight parity.")
        weights_identical = False if require_files_exist else None
    else:
        warnings.append("No weights SHA256 provided or embedded in logs.")

    # Check binary distinctness
    binaries_distinct: Optional[bool] = None
    if v21_bin_sha and v22_bin_sha:
        binaries_distinct = (v21_bin_sha != v22_bin_sha)
        if not binaries_distinct and not allow_identical_binaries:
            errors.append(
                f"BINARY HASH COLLISION: v21 and v22 resolved to identical SHA256 {v21_bin_sha[:16]}... "
                f"(stale binary upload or wrong path?)"
            )
    elif v21_bin_sha or v22_bin_sha:
        warnings.append("Only one binary SHA256 was available; verify both v21 and v22 binaries.")
    else:
        warnings.append("No binary SHA256 provided or embedded in logs.")

    ok = len(errors) == 0
    report = {
        "ok": ok,
        "v21_binary": str(v21_binary or ""),
        "v22_binary": str(v22_binary or ""),
        "v21_binary_sha256": v21_bin_sha,
        "v21_binary_source": v21_bin_src,
        "v22_binary_sha256": v22_bin_sha,
        "v22_binary_source": v22_bin_src,
        "binaries_distinct": binaries_distinct,
        "weights": str(weights or ""),
        "v21_weights_sha256": v21_w_sha,
        "v21_weights_source": v21_w_src,
        "v22_weights_sha256": v22_w_sha,
        "v22_weights_source": v22_w_src,
        "weights_identical": weights_identical,
        "errors": errors,
        "warnings": warnings,
    }
    if strict and not ok:
        raise IntegrityError("; ".join(errors))
    return report


# ============================================================================
# Zero-Torch Telemetry Ingestion (.npz, .fct1/.fct1.gz, JSONL traces, eval_games)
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
    has_raw_k = all(b.raw_k is not None for b in non_empty)
    return DecisionBank(
        sub_id=np.concatenate([b.sub_id for b in non_empty], axis=0),
        cand_feat=np.concatenate([_pad_last_k(b.cand_feat, max_k, 0.0) for b in non_empty], axis=0),
        cand_verb=np.concatenate([_pad_last_k(b.cand_verb, max_k, 0) for b in non_empty], axis=0),
        cand_mask=np.concatenate([_pad_last_k(b.cand_mask, max_k, False) for b in non_empty], axis=0),
        chosen_idx=np.concatenate([b.chosen_idx for b in non_empty], axis=0),
        world_feat=np.concatenate([b.world_feat for b in non_empty], axis=0) if has_wf else None,  # type: ignore[arg-type]
        turn=np.concatenate([b.turn for b in non_empty], axis=0) if has_turn else None,  # type: ignore[arg-type]
        raw_k=np.concatenate([b.raw_k for b in non_empty], axis=0) if has_raw_k else None,  # type: ignore[arg-type]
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


def load_fct1_decision_bank(path: Path, *, seat: Optional[int] = 0) -> DecisionBank:
    """Fast zero-torch streaming parser for `.fct1` / `.fct1.gz` telemetry files.

    Matches `CivFCNet::FCT1Recorder` & `scripts/fc_eval.py:parse_fct1_space_funnel`
    binary layout exactly (supports both FP16 and FP32 payloads).
    """
    raw = gzip.open(path, "rb").read() if str(path).lower().endswith(".gz") else path.read_bytes()
    n_bytes = len(raw)
    if n_bytes < 24:
        return DecisionBank.empty()

    hdr_struct = _FCT1_HDR
    ftype_struct = _FCT1_FTYPE
    wmeta_struct = _FCT1_WMETA
    dmeta_struct = _FCT1_DMETA

    magic, ver, dw, dc, fdtype, _res = hdr_struct.unpack_from(raw, 0)
    if magic != _FCT1_MAGIC or ver != _FCT1_VERSION:
        return DecisionBank.empty()
    is_fp16 = int(fdtype) == 1
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    dw = int(dw) if int(dw) > 0 else 24
    dc = int(dc) if int(dc) > 0 else 16

    pos = hdr_struct.size
    worlds: Dict[Tuple[int, int], np.ndarray] = {}
    sub_ids: List[int] = []
    turns: List[int] = []
    chosen_idxs: List[int] = []
    cand_feats_list: List[np.ndarray] = []
    cand_verbs_list: List[np.ndarray] = []
    cand_masks_list: List[np.ndarray] = []
    world_feats_list: List[np.ndarray] = []

    while pos + 4 <= n_bytes:
        (ft,) = ftype_struct.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + wmeta_struct.size + 64 + 64 + 256 + 1024 > n_bytes:
                break
            weid, _t, s_id, _mw, _mh, _wx, n_act, has_mp, _pad = wmeta_struct.unpack_from(raw, pos)
            pos += wmeta_struct.size
            # type_id(64), mask(64), hex_qr(256), rel_packed(1024)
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
            if pos + dmeta_struct.size + 16 * f_sz > n_bytes:
                break
            turn, s_id, sub_id, _ist, _orig, k_cands, weid, _q0, _r0, ch, _pad, _lp, _val = dmeta_struct.unpack_from(
                raw, pos
            )
            pos += dmeta_struct.size + 16 * f_sz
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
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        rows.append(item)
    return rows


def load_audit_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class ArmTelemetry:
    label: str
    bank: DecisionBank = field(default_factory=DecisionBank.empty)
    override_traces: List[Dict[str, Any]] = field(default_factory=list)
    funnel_events: List[Dict[str, Any]] = field(default_factory=list)
    probe1_traces: List[Dict[str, Any]] = field(default_factory=list)
    probe2_funnels: List[Dict[str, Any]] = field(default_factory=list)
    eval_games: List[Dict[str, Any]] = field(default_factory=list)
    audit_jsons: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)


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


def discover_arm_files(arm_dir: Path) -> Tuple[List[Path], List[Path], List[Path], List[Path]]:
    """Auto-discover (npz, fct1, jsonl, audit_json) files under an arm directory."""
    npzs: List[Path] = []
    fct1s: List[Path] = []
    jsonls: List[Path] = []
    audits: List[Path] = []
    if not arm_dir.exists():
        return npzs, fct1s, jsonls, audits
    for p in sorted(arm_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith(".npz"):
            npzs.append(p)
        elif low.endswith(".fct1") or low.endswith(".fct1.gz"):
            fct1s.append(p)
        elif low.endswith(".jsonl"):
            if low.startswith("shard_") and (p.parent / "eval_games.jsonl").is_file():
                continue
            jsonls.append(p)
        elif low.endswith(".json") and "audit" in low:
            audits.append(p)
    return npzs, fct1s, jsonls, audits


def load_arm_telemetry(
    label: str,
    *,
    arm_dir: Optional[Path] = None,
    npz_paths: Sequence[Path] = (),
    fct1_paths: Sequence[Path] = (),
    trace_paths: Sequence[Path] = (),
    eval_paths: Sequence[Path] = (),
    audit_paths: Sequence[Path] = (),
    seat: Optional[int] = 0,
) -> ArmTelemetry:
    all_npz = list(npz_paths)
    all_fct1 = list(fct1_paths)
    all_jsonl = list(trace_paths) + list(eval_paths)
    all_audit = list(audit_paths)

    if arm_dir is not None:
        d_npz, d_fct1, d_jsonl, d_audit = discover_arm_files(arm_dir)
        all_npz.extend(d_npz)
        all_fct1.extend(d_fct1)
        all_jsonl.extend(d_jsonl)
        all_audit.extend(d_audit)

    # Deduplicate preserving order
    def _dedup(paths: Sequence[Path]) -> List[Path]:
        seen = set()
        out: List[Path] = []
        for p in paths:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        return out

    all_npz = _dedup(all_npz)
    all_fct1 = _dedup(all_fct1)
    all_jsonl = _dedup(all_jsonl)
    all_audit = _dedup(all_audit)

    banks: List[DecisionBank] = []
    sources: List[str] = []
    for p in all_npz:
        banks.append(load_npz_decision_bank(p))
        sources.append(str(p))
    for p in all_fct1:
        banks.append(load_fct1_decision_bank(p, seat=seat))
        sources.append(str(p))

    raw_rows: List[Dict[str, Any]] = []
    for p in all_jsonl:
        raw_rows.extend(load_jsonl_records(p))
        sources.append(str(p))

    audits: List[Dict[str, Any]] = []
    for p in all_audit:
        a = load_audit_json(p)
        if a:
            audits.append(a)
            sources.append(str(p))

    eval_games, override_traces, funnel_events, probe1_traces, probe2_funnels = partition_jsonl_rows(raw_rows)
    return ArmTelemetry(
        label=label,
        bank=concat_decision_banks(banks),
        override_traces=override_traces,
        funnel_events=funnel_events,
        probe1_traces=probe1_traces,
        probe2_funnels=probe2_funnels,
        eval_games=eval_games,
        audit_jsons=audits,
        sources=sources,
    )


# ============================================================================
# 4-Stage Action Funnel Computation (legal -> shown -> selected -> executed)
# ============================================================================

def _empty_stage_bucket() -> Dict[str, Any]:
    return {
        "decisions": 0,
        "legal": 0,
        "shown": 0,
        "selected": 0,
        "executed": 0,
        "truncated_dropped": 0,
        "truncation_events": 0,
        "sentinel_pruned": 0,
        "accepted_true_but_discarded": 0,
        "emergency_interrupt_discards": 0,
        "fixd_strip_overrides": 0,
        "safestep_overrides": 0,
        "sweep_or_noprogress_overrides": 0,
        "rejected_explicit": 0,
        "bootstrap_fallback": 0,
        "max_raw_k": 0,
    }


def _finalize_stage_bucket(b: Dict[str, Any], *, is_slice: bool = False) -> Dict[str, Any]:
    out = dict(b)
    if is_slice:
        # Strict monotonic 4-stage funnel for focused action slices
        out["legal"] = max(out["legal"], out["shown"] + out["truncated_dropped"] + out["sentinel_pruned"])
        out["shown"] = min(out["shown"], out["legal"])
        out["selected"] = min(out["selected"], out["shown"]) if out["shown"] > 0 else out["selected"]
        lost = out["accepted_true_but_discarded"] + out["rejected_explicit"]
        out["executed"] = max(0, out["selected"] - lost)
        out["shown_over_legal"] = safe_rate(out["shown"], out["legal"])
        out["selected_over_shown"] = safe_rate(out["selected"], out["shown"])
        out["executed_over_selected"] = safe_rate(out["executed"], out["selected"])
        out["executed_over_legal"] = safe_rate(out["executed"], out["legal"])
    else:
        # Subsystem level: legal/shown count candidate opportunities; selected/executed count decisions!
        out["legal"] = max(out["legal"], out["shown"] + out["truncated_dropped"] + out["sentinel_pruned"])
        neural_selected = max(0, out["selected"] - out["bootstrap_fallback"])
        lost = out["accepted_true_but_discarded"] + out["rejected_explicit"]
        out["executed"] = max(0, neural_selected - lost)
        out["shown_over_legal"] = safe_rate(out["shown"], out["legal"])
        out["selected_over_shown"] = safe_rate(out["selected"], out["decisions"]) if out["decisions"] > 0 else None
        out["executed_over_selected"] = safe_rate(out["executed"], out["selected"])
        out["executed_over_legal"] = (
            (out["shown_over_legal"] * out["executed_over_selected"])
            if (out["shown_over_legal"] is not None and out["executed_over_selected"] is not None)
            else None
        )
    out["silent_discard_rate"] = safe_rate(out["accepted_true_but_discarded"], max(out["selected"], out["decisions"]))
    return out


def _classify_override_record(rec: Mapping[str, Any]) -> Dict[str, Any]:
    """Classify one `CIV5_FC_TRACE_OVERRIDES=1` record into exact funnel failure buckets."""
    ob = str(rec.get("overridden_by", "") or "").strip()
    reason = str(rec.get("override_reason", "") or "").strip()
    low = f"{ob} {reason}".lower()
    sd = rec.get("state_delta") if isinstance(rec.get("state_delta"), Mapping) else {}
    executed = bool(rec.get("executed", True))
    if "actual_executed" in rec:
        actual_executed = bool(rec["actual_executed"])
    elif "actual_executed" in sd:
        actual_executed = bool(sd["actual_executed"])
    else:
        actual_executed = executed

    # Did OwnershipAudit / engine claim accepted=true despite discarding or reversing the choice?
    audit_accepted_raw = rec.get("audit_accepted", sd.get("audit_accepted", None))

    is_truncation = ("truncate" in low) or ("raw_k" in sd and int(sd.get("raw_k", 0) or 0) > int(sd.get("kept_k", MAX_SCORED_CANDS) or MAX_SCORED_CANDS))
    is_sentinel = ("sentinel" in low) or ("int_max" in low)
    is_bootstrap = ("bootstrap" in low) or ("scorer_false" in low) or ("nonfinite" in low)
    is_emergency = ("emergencyinterrupt" in low) or ("non_mil_def_discarded" in low) or ("bemergencyinterrupt" in low)
    is_fixd = ("fixd" in low) or ("starvationguard" in low) or ("netfoodx100" in low) or ("double_sub" in low)
    is_safestep = "safesteptoward" in low
    is_sweep_or_noprog = ("noprogressfinishmoves" in low) or ("sweep" in low) or ("offcitytradeskip" in low)

    # Silent accepted=true discard detection:
    #   1. Explicit `audit_accepted == True` while `actual_executed == False` (or `executed == False`)
    #   2. Known silent-override C++ hooks that log `RecordOrderExecution(..., true)` while dropping/reversing:
    #      EmergencyInterruptFilter, FixD_StarvationGuard, SafeStepToward_Reroute, NoProgressFinishMoves, RunFullControlUnits_Sweep
    if audit_accepted_raw is True and (not actual_executed or not executed or is_fixd or is_safestep):
        is_accepted_true_discard = True
    elif is_emergency or is_fixd or is_safestep or is_sweep_or_noprog:
        # Even if v21 emits executed=false on EmergencyInterruptFilter, OwnershipAudit logged accepted=true!
        is_accepted_true_discard = True if (audit_accepted_raw is None or bool(audit_accepted_raw)) else False
    else:
        is_accepted_true_discard = False

    is_explicit_reject = (not actual_executed or not executed) and not is_accepted_true_discard and not is_truncation and not is_sentinel and not is_bootstrap

    # Optional slice attribution from trace metadata / verb / tag
    req_verb = int(rec.get("requested_verb", -1) or -1)
    req_tag = str(rec.get("chosen_tag", rec.get("requested_tag", sd.get("chosen_tag", ""))) or "").upper()
    explicit_slice = str(rec.get("slice", sd.get("slice", "")) or "").upper()
    slices: List[str] = []
    if explicit_slice in CORE_SLICES:
        slices.append(explicit_slice)
    else:
        sub = normalize_sub_id(rec.get("sub_id", rec.get("subsystem", -1)))
        if sub == SUB_CITY_PRODUCTION:
            if "APOLLO" in req_tag or (req_verb == VERB_PROD_CREATE and bool(sd.get("is_spaceship", False))):
                slices.extend(["SPACE_APOLLO", "SPACE_COMBINED"])
            elif "SS_" in req_tag or "SPACESHIP" in req_tag or (req_verb == VERB_PROD_TRAIN and bool(sd.get("is_spaceship", False))):
                slices.extend(["SPACE_SS_PART", "SPACE_COMBINED"])
        elif sub == SUB_CITY_CITIZENS:
            if is_fixd or "SCI" in req_tag or int(rec.get("requested_id", -1) or -1) == 99:
                slices.append("SCIENTIST_STAFF")
        elif sub == SUB_TRADE_ROUTE:
            if req_verb == VERB_TR_RELOCATE or "RELOC" in req_tag:
                slices.append("TR_RELOCATE")
        elif sub == SUB_DIPLOMACY_PROACTIVE:
            if is_sentinel or req_verb == VERB_DIPLO_COOP_TRADE or "LUX" in req_tag or "DEAL" in low:
                slices.append("DIPLO_LUXURY_COOP")
        elif sub == SUB_CITY_COMBAT:
            if req_verb == VERB_CITY_COMBAT_LETHAL or "KILL" in req_tag:
                slices.append("CITY_COMBAT_LETHAL")

    raw_k = int(sd.get("raw_k", rec.get("raw_k", 0)) or 0)
    kept_k = int(sd.get("kept_k", rec.get("kept_k", MAX_SCORED_CANDS if raw_k > MAX_SCORED_CANDS else raw_k)) or 0)
    dropped_k = max(0, raw_k - kept_k) if is_truncation else 0

    return {
        "sub_id": normalize_sub_id(rec.get("sub_id", rec.get("subsystem", -1))),
        "overridden_by": ob,
        "override_reason": reason,
        "is_truncation": is_truncation,
        "is_sentinel": is_sentinel,
        "is_bootstrap": is_bootstrap,
        "is_emergency": is_emergency,
        "is_fixd": is_fixd,
        "is_safestep": is_safestep,
        "is_sweep_or_noprog": is_sweep_or_noprog,
        "is_accepted_true_discard": is_accepted_true_discard,
        "is_explicit_reject": is_explicit_reject,
        "raw_k": raw_k,
        "kept_k": kept_k,
        "dropped_k": dropped_k,
        "slices": list(dict.fromkeys(slices)),
        "dropped_slices": [
            str(s).upper() for s in (sd.get("dropped_slices") or []) if str(s).upper() in CORE_SLICES
        ],
    }


def compute_arm_funnel(telemetry: ArmTelemetry) -> Dict[str, Any]:
    """Compute exact 4-stage action funnel + deep diagnostics for one arm (`v21` or `v22`)."""
    bank = telemetry.bank
    sub_buckets: Dict[int, Dict[str, Any]] = {sid: _empty_stage_bucket() for sid in range(15)}
    slice_buckets: Dict[str, Dict[str, Any]] = {name: _empty_stage_bucket() for name in CORE_SLICES}
    override_reasons: collections.Counter[str] = collections.Counter()

    # Additional slice-specific diagnostics
    tr_diag = {
        "both_active_and_reloc_legal": 0,
        "reloc_when_active_legal": 0,
        "overall_reloc_selected": 0,
        "overall_tr_decisions": 0,
        "active_route_selected": 0,
        "internal_selected": 0,
        "external_selected": 0,
        "off_city_skips": 0,
    }
    cit_diag = {
        "korea_open_slot_decisions": 0,
        "korea_staff_sci_selected": 0,
        "probe1_rows": len(telemetry.probe1_traces),
        "probe1_korea_open": 0,
        "probe1_korea_worked_any": 0,
        "probe1_korea_food_secure_stripped": 0,
    }
    diplo_diag = {
        "nontrivial_decisions": 0,
        "wait_or_reject_selected": 0,
        "probe2_legal": 0,
        "probe2_survived": 0,
        "int_max_sentinel_kills": 0,
    }
    combat_diag = {
        "city_fire_legal": 0,
        "city_fire_selected": 0,
        "verb18_mislabeled_kills": 0,
        "verb18_embarked_false_pos": 0,
    }
    space_diag = {
        "gp_ss_add_true": 0,
        "gp_hurry_ww_false_pos": 0,
        "gp_ss_move_false_pos": 0,
        "gp_ss_legacy_eval_formula": 0,
        "eval_apollo_offered": 0,
        "eval_apollo_picked": 0,
        "eval_ss_offered": 0,
        "eval_ss_picked": 0,
        "eval_ss_parts_added_legacy": 0,
        "eval_ss_launched": 0,
    }

    # 1. Ingest DecisionBank (.npz + .fct1)
    if bank.size > 0:
        n_rows = bank.size
        k_width = int(bank.cand_mask.shape[1])
        for idx in range(n_rows):
            sid = int(bank.sub_id[idx])
            if sid < 0 or sid >= 15:
                continue
            m = bank.cand_mask[idx]
            k_shown = int(np.count_nonzero(m))
            ch = int(bank.chosen_idx[idx])
            if k_shown <= 0 or ch < 0 or ch >= k_width or not bool(m[ch]):
                continue

            raw_k_i = int(bank.raw_k[idx]) if bank.raw_k is not None else k_shown
            raw_k_i = max(raw_k_i, k_shown)
            dropped_i = max(0, raw_k_i - k_shown)

            sb = sub_buckets[sid]
            sb["decisions"] += 1
            sb["shown"] += k_shown
            sb["legal"] += raw_k_i
            sb["selected"] += 1
            if dropped_i > 0:
                sb["truncated_dropped"] += dropped_i
                sb["truncation_events"] += 1
            if raw_k_i > sb["max_raw_k"]:
                sb["max_raw_k"] = raw_k_i

            verbs = bank.cand_verb[idx, m]
            cf = bank.cand_feat[idx, m]
            ch_verb = int(bank.cand_verb[idx, ch])
            ch_cf = bank.cand_feat[idx, ch]

            # Focused slice extraction
            if sid == SUB_CITY_PRODUCTION:
                has_apollo = bool(np.any((verbs == VERB_PROD_CREATE) & (cf[:, 12] > 0.75)))
                has_ss = bool(np.any((verbs == VERB_PROD_TRAIN) & (cf[:, 12] > 0.75)))
                picked_apollo = (ch_verb == VERB_PROD_CREATE) and (float(ch_cf[12]) > 0.75)
                picked_ss = (ch_verb == VERB_PROD_TRAIN) and (float(ch_cf[12]) > 0.75)
                if has_apollo:
                    b = slice_buckets["SPACE_APOLLO"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if picked_apollo:
                        b["selected"] += 1
                if has_ss:
                    b = slice_buckets["SPACE_SS_PART"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if picked_ss:
                        b["selected"] += 1
                if has_apollo or has_ss:
                    b = slice_buckets["SPACE_COMBINED"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if picked_apollo or picked_ss:
                        b["selected"] += 1

            elif sid == SUB_CITY_CITIZENS:
                has_staff_sci = bool(np.any(cf[:, 13] > 0.5))
                if has_staff_sci:
                    b = slice_buckets["SCIENTIST_STAFF"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    picked_staff = float(ch_cf[13]) > 0.5
                    if picked_staff:
                        b["selected"] += 1
                    is_korea = bool(
                        bank.world_feat is not None
                        and bank.world_feat.shape[1] > WORLD_SLOT_CIV_TRAIT
                        and float(bank.world_feat[idx, WORLD_SLOT_CIV_TRAIT, CIV_TRAIT_SPEC_SCI_IDX]) > 0.5
                    )
                    if is_korea:
                        cit_diag["korea_open_slot_decisions"] += 1
                        if picked_staff:
                            cit_diag["korea_staff_sci_selected"] += 1

            elif sid == SUB_TRADE_ROUTE:
                tr_diag["overall_tr_decisions"] += 1
                has_active = bool(np.any(np.isin(verbs, VERB_TR_ACTIVE)))
                has_reloc = bool(np.any((verbs == VERB_TR_RELOCATE) | (cf[:, 13] > 0.5)))
                ch_is_reloc = (ch_verb == VERB_TR_RELOCATE) or (float(ch_cf[13]) > 0.5)
                if has_reloc:
                    b = slice_buckets["TR_RELOCATE"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if ch_is_reloc:
                        b["selected"] += 1
                if ch_is_reloc:
                    tr_diag["overall_reloc_selected"] += 1
                elif ch_verb in VERB_TR_ACTIVE:
                    tr_diag["active_route_selected"] += 1
                    if ch_verb in (33, 34):
                        tr_diag["internal_selected"] += 1
                    else:
                        tr_diag["external_selected"] += 1
                if has_active and has_reloc:
                    tr_diag["both_active_and_reloc_legal"] += 1
                    if ch_is_reloc:
                        tr_diag["reloc_when_active_legal"] += 1

            elif sid == SUB_DIPLOMACY_PROACTIVE:
                if k_shown >= 2:
                    diplo_diag["nontrivial_decisions"] += 1
                    if ch_verb == VERB_DIPLO_WAIT_REJECT:
                        diplo_diag["wait_or_reject_selected"] += 1
                if bool(np.any(verbs == VERB_DIPLO_COOP_TRADE)):
                    b = slice_buckets["DIPLO_LUXURY_COOP"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if ch_verb == VERB_DIPLO_COOP_TRADE:
                        b["selected"] += 1

            elif sid == SUB_CITY_COMBAT:
                if bool(np.any(np.isin(verbs, VERB_CITY_COMBAT_FIRE))):
                    combat_diag["city_fire_legal"] += 1
                    if ch_verb in VERB_CITY_COMBAT_FIRE:
                        combat_diag["city_fire_selected"] += 1
                # CivFullControlNet.h:3521 bug: feat[8] is isKill, feat[11] is isEmbarked!
                lethal_mask = cf[:, 8] > 0.5
                if bool(np.any(lethal_mask)):
                    b = slice_buckets["CITY_COMBAT_LETHAL"]
                    b["decisions"] += 1
                    b["legal"] += 1
                    b["shown"] += 1
                    if float(ch_cf[8]) > 0.5 and ch_verb in VERB_CITY_COMBAT_FIRE:
                        b["selected"] += 1
                    combat_diag["verb18_mislabeled_kills"] += int(np.sum(lethal_mask & (verbs != VERB_CITY_COMBAT_LETHAL)))
                embarked_nonkill = (cf[:, 11] > 0.5) & (cf[:, 8] <= 0.5) & (verbs == VERB_CITY_COMBAT_LETHAL)
                combat_diag["verb18_embarked_false_pos"] += int(np.sum(embarked_nonkill))

            elif sid == SUB_GREAT_PEOPLE:
                # Reconcile legacy fc_eval.py:772 `ss_parts_added` false positives!
                f0 = float(ch_cf[0])
                f2 = float(ch_cf[2])
                f12 = float(ch_cf[12])
                if f12 > 0.75 and f0 >= 3.5 and f2 >= 2.5:
                    space_diag["gp_ss_legacy_eval_formula"] += 1
                    if ch_verb == VERB_GP_ACTIVE and 3.9 <= f0 <= 4.15 and 2.9 <= f2 <= 3.15:
                        space_diag["gp_ss_add_true"] += 1
                    elif ch_verb == VERB_GP_ACTIVE and f0 >= 9.0 and f2 >= 3.9:
                        space_diag["gp_hurry_ww_false_pos"] += 1
                    elif ch_verb == VERB_GP_MOVE and 3.7 <= f0 <= 3.9 and 2.7 <= f2 <= 2.9:
                        space_diag["gp_ss_move_false_pos"] += 1

    # 2. Ingest explicit `funnel_event` JSONL records (if provided alongside or without .npz/.fct1)
    for ev in telemetry.funnel_events:
        sid = normalize_sub_id(ev.get("sub_id", ev.get("subsystem", -1)))
        legal_c = int(ev.get("legal_count", ev.get("raw_k", 0)) or 0)
        shown_c = int(ev.get("shown_count", ev.get("kept_k", legal_c)) or 0)
        legal_c = max(legal_c, shown_c)
        dropped_c = max(0, legal_c - shown_c)
        sel_c = int(ev.get("selected_count", 1) or 0)
        exec_ok = bool(ev.get("executed", True))
        audit_acc = bool(ev.get("audit_accepted", True))
        if 0 <= sid < 15:
            sb = sub_buckets[sid]
            sb["decisions"] += 1
            sb["legal"] += legal_c
            sb["shown"] += shown_c
            sb["selected"] += sel_c
            if dropped_c > 0:
                sb["truncated_dropped"] += dropped_c
                sb["truncation_events"] += 1
            if legal_c > sb["max_raw_k"]:
                sb["max_raw_k"] = legal_c
            if not exec_ok and audit_acc:
                sb["accepted_true_but_discarded"] += 1
            elif not exec_ok:
                sb["rejected_explicit"] += 1
        sl = str(ev.get("slice", "") or "").upper()
        if sl in slice_buckets:
            b = slice_buckets[sl]
            b["decisions"] += 1
            b["legal"] += int(ev.get("slice_legal", 1) or 0)
            b["shown"] += int(ev.get("slice_shown", 1 if dropped_c == 0 else 0) or 0)
            b["selected"] += int(ev.get("slice_selected", 0) or 0)
            if int(ev.get("slice_legal", 0) or 0) > int(ev.get("slice_shown", 0) or 0):
                b["truncated_dropped"] += int(ev.get("slice_legal", 0)) - int(ev.get("slice_shown", 0))
                b["truncation_events"] += 1
            if not exec_ok and audit_acc and int(ev.get("slice_selected", 0) or 0) > 0:
                b["accepted_true_but_discarded"] += 1
            elif not exec_ok and int(ev.get("slice_selected", 0) or 0) > 0:
                b["rejected_explicit"] += 1

    # 3. Ingest `CIV5_FC_TRACE_OVERRIDES=1` records
    for rec in telemetry.override_traces:
        c = _classify_override_record(rec)
        sid = c["sub_id"]
        sub_name = SUBSYSTEM_NAMES.get(sid, f"SUB_{sid}")
        ob = c["overridden_by"] or ("ExplicitReject" if c["is_explicit_reject"] else "TraceEvent")
        rsn = c["override_reason"] or "unspecified"

        if c["is_truncation"] or c["is_sentinel"] or c["is_bootstrap"] or c["is_accepted_true_discard"] or c["is_explicit_reject"]:
            override_reasons[f"{sub_name}|{ob}|{rsn}"] += 1

        if 0 <= sid < 15:
            sb = sub_buckets[sid]
            if c["is_truncation"] and c["dropped_k"] > 0:
                sb["truncated_dropped"] += c["dropped_k"]
                sb["truncation_events"] += 1
                sb["legal"] += c["dropped_k"]
                if c["raw_k"] > sb["max_raw_k"]:
                    sb["max_raw_k"] = c["raw_k"]
            if c["is_sentinel"]:
                sb["sentinel_pruned"] += 1
                sb["legal"] += 1
                if sid == SUB_DIPLOMACY_PROACTIVE:
                    diplo_diag["int_max_sentinel_kills"] += 1
            if c["is_bootstrap"]:
                sb["bootstrap_fallback"] += 1
            if c["is_accepted_true_discard"]:
                sb["accepted_true_but_discarded"] += 1
                if c["is_emergency"]:
                    sb["emergency_interrupt_discards"] += 1
                if c["is_fixd"]:
                    sb["fixd_strip_overrides"] += 1
                if c["is_safestep"]:
                    sb["safestep_overrides"] += 1
                if c["is_sweep_or_noprog"]:
                    sb["sweep_or_noprogress_overrides"] += 1
                    if "offcitytradeskip" in f"{ob} {rsn}".lower():
                        tr_diag["off_city_skips"] += 1
            elif c["is_explicit_reject"]:
                sb["rejected_explicit"] += 1

        # Slice attribution for truncation drops, sentinel kills, and silent discards
        for ds in c["dropped_slices"]:
            if ds in slice_buckets:
                slice_buckets[ds]["truncated_dropped"] += 1
                slice_buckets[ds]["truncation_events"] += 1
                slice_buckets[ds]["legal"] += 1
        for sl in c["slices"]:
            if sl not in slice_buckets:
                continue
            b = slice_buckets[sl]
            if c["is_sentinel"]:
                b["sentinel_pruned"] += 1
                b["legal"] += 1
            if c["is_accepted_true_discard"]:
                b["accepted_true_but_discarded"] += 1
                if c["is_emergency"]:
                    b["emergency_interrupt_discards"] += 1
                if c["is_fixd"]:
                    b["fixd_strip_overrides"] += 1
                if c["is_safestep"]:
                    b["safestep_overrides"] += 1
            elif c["is_explicit_reject"]:
                b["rejected_explicit"] += 1

    # 4. Ingest Probe 1 (Korea specialist stripping) & Probe 2 (Diplomacy luxury funnel)
    for tr in telemetry.probe1_traces:
        civ = str(tr.get("civ", "")).upper()
        sci_slots = int(tr.get("sci_slots", 0) or 0)
        all_slots = int(tr.get("all_slots", sci_slots) or 0)
        tot_specs = int(tr.get("tot_specs", tr.get("sci_worked", 0)) or 0)
        net_food_pre = int(tr.get("net_food_pre", 0) or 0)
        if "KOREA" in civ and all_slots > 0:
            cit_diag["probe1_korea_open"] += 1
            if tot_specs > 0:
                cit_diag["probe1_korea_worked_any"] += 1
            if net_food_pre >= 200 and tot_specs == 0 and str(tr.get("probe_forced_action", "none")) != "alt_tile":
                cit_diag["probe1_korea_food_secure_stripped"] += 1

    for pf in telemetry.probe2_funnels:
        is_legal = int(pf.get("legal", 0) or 0) == 1
        survived = str(pf.get("drop_reason", "")) == "survived_as_sell"
        has_int_max = any(
            "val" in k and isinstance(v, (int, float)) and abs(int(v)) >= INT_MAX_SENTINEL - 1
            for k, v in pf.items()
        )
        if is_legal:
            diplo_diag["probe2_legal"] += 1
            if not survived:
                slice_buckets["DIPLO_LUXURY_COOP"]["sentinel_pruned"] += 1
                slice_buckets["DIPLO_LUXURY_COOP"]["legal"] += 1
                sub_buckets[SUB_DIPLOMACY_PROACTIVE]["sentinel_pruned"] += 1
                sub_buckets[SUB_DIPLOMACY_PROACTIVE]["legal"] += 1
        if survived:
            diplo_diag["probe2_survived"] += 1
        if has_int_max:
            diplo_diag["int_max_sentinel_kills"] += 1

    # 5. Ingest eval_games.jsonl & audit.json cp_leak / forced_probe / space telemetry
    valid_eval = [g for g in telemetry.eval_games if int(g.get("rc", 0) or 0) == 0]
    cp_leak_eval = sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in valid_eval)
    missing_audit_eval = sum(1 for g in valid_eval if int(g.get("cp_leak", 0) or 0) < 0)
    unhandled_eval = sum(max(0, int(g.get("unhandled", 0) or 0)) for g in valid_eval)
    forced_probe_eval = sum(max(0, int(g.get("forced_probe_actions", 0) or 0)) for g in valid_eval)

    cp_leak_audit = 0
    unhandled_audit = 0
    forced_probe_audit = 0
    for a in telemetry.audit_jsons:
        # Support flat audit JSON or `players[0]` structure
        if "cp_leak" in a:
            cp_leak_audit += max(0, int(a.get("cp_leak", 0) or 0))
            unhandled_audit += max(0, int(a.get("unhandled", 0) or 0))
            forced_probe_audit += max(0, int(a.get("forced_probe_actions", 0) or 0))
        elif isinstance(a.get("players"), list):
            for p in a["players"]:
                if isinstance(p, Mapping) and int(p.get("seat", p.get("player", 0))) == 0:
                    cp_leak_audit += max(0, int(p.get("cp_leak", p.get("legacy_cp_orders", 0)) or 0))
                    unhandled_audit += max(0, int(p.get("unhandled", p.get("unhandled_events", 0)) or 0))
                    forced_probe_audit += max(0, int(p.get("forced_probe_actions", 0) or 0))

    cp_leak_total = cp_leak_eval + cp_leak_audit
    unhandled_total = unhandled_eval + unhandled_audit
    forced_probe_total = forced_probe_eval + forced_probe_audit

    space_diag["eval_apollo_offered"] = sum(int(g.get("apollo_offered", 0) or 0) for g in valid_eval)
    space_diag["eval_apollo_picked"] = sum(int(g.get("apollo_picked", 0) or 0) for g in valid_eval)
    space_diag["eval_ss_offered"] = sum(int(g.get("ss_parts_offered", 0) or 0) for g in valid_eval)
    space_diag["eval_ss_picked"] = sum(int(g.get("ss_parts_picked", 0) or 0) for g in valid_eval)
    space_diag["eval_ss_parts_added_legacy"] = sum(int(g.get("ss_parts_added", 0) or 0) for g in valid_eval)
    space_diag["eval_ss_launched"] = sum(1 for g in valid_eval if bool(g.get("ss_launched", False)))

    # Finalize subsystem buckets & ALL rollup
    subsystems_out: Dict[str, Dict[str, Any]] = {}
    all_rollup = _empty_stage_bucket()
    for sid in range(15):
        name = SUBSYSTEM_NAMES[sid]
        b = sub_buckets[sid]
        fin = _finalize_stage_bucket(b, is_slice=False)
        if sid in CORE_SUBSYSTEMS or fin["decisions"] > 0 or fin["legal"] > 0 or fin["accepted_true_but_discarded"] > 0:
            subsystems_out[name] = fin
        for k in (
            "decisions",
            "legal",
            "shown",
            "selected",
            "executed",
            "truncated_dropped",
            "truncation_events",
            "sentinel_pruned",
            "accepted_true_but_discarded",
            "emergency_interrupt_discards",
            "fixd_strip_overrides",
            "safestep_overrides",
            "sweep_or_noprogress_overrides",
            "rejected_explicit",
            "bootstrap_fallback",
        ):
            all_rollup[k] += fin[k]
        if fin["max_raw_k"] > all_rollup["max_raw_k"]:
            all_rollup["max_raw_k"] = fin["max_raw_k"]

    all_rollup_fin = _finalize_stage_bucket(all_rollup, is_slice=False)
    slices_out = {name: _finalize_stage_bucket(slice_buckets[name], is_slice=True) for name in CORE_SLICES}

    # Computed summary rates for key diagnostics
    tr_diag["reloc_when_active_rate"] = safe_rate(
        tr_diag["reloc_when_active_legal"], tr_diag["both_active_and_reloc_legal"]
    )
    tr_diag["overall_reloc_rate"] = safe_rate(tr_diag["overall_reloc_selected"], tr_diag["overall_tr_decisions"])
    cit_diag["korea_staff_sci_rate"] = safe_rate(
        cit_diag["korea_staff_sci_selected"], cit_diag["korea_open_slot_decisions"]
    )
    diplo_diag["wait_rate"] = safe_rate(diplo_diag["wait_or_reject_selected"], diplo_diag["nontrivial_decisions"])
    combat_diag["city_fire_rate"] = safe_rate(combat_diag["city_fire_selected"], combat_diag["city_fire_legal"])

    return {
        "label": telemetry.label,
        "sources": telemetry.sources,
        "totals": {
            "bank_decisions": bank.size,
            "override_traces": len(telemetry.override_traces),
            "funnel_events": len(telemetry.funnel_events),
            "eval_games_valid": len(valid_eval),
            "audit_jsons": len(telemetry.audit_jsons),
            "cp_leak": cp_leak_total,
            "missing_audit_games": missing_audit_eval,
            "unhandled": unhandled_total,
            "forced_probe_actions": forced_probe_total,
            "accepted_true_but_discarded": all_rollup_fin["accepted_true_but_discarded"],
            "emergency_interrupt_discards": all_rollup_fin["emergency_interrupt_discards"],
            "fixd_strip_overrides": all_rollup_fin["fixd_strip_overrides"],
            "truncated_dropped": all_rollup_fin["truncated_dropped"],
            "sentinel_pruned": all_rollup_fin["sentinel_pruned"],
            "rejected_explicit": all_rollup_fin["rejected_explicit"],
            "bootstrap_fallback": all_rollup_fin["bootstrap_fallback"],
        },
        "all_subsystems": all_rollup_fin,
        "subsystems": subsystems_out,
        "slices": slices_out,
        "diagnostics": {
            "trade_route": tr_diag,
            "city_citizens": cit_diag,
            "diplomacy": diplo_diag,
            "city_combat": combat_diag,
            "space_reconciliation": space_diag,
        },
        "top_override_reasons": [
            {"reason": k, "count": int(v)} for k, v in override_reasons.most_common(15)
        ],
    }


# ============================================================================
# Paired Turn-0 Outcome Validator (Unassisted Non-Time / Time / T360 Cutoffs)
# ============================================================================

def _classify_turn0_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    official_ended = bool(row.get("official_ended", False))
    official_win = bool(row.get("official_win", False))
    vtype = str(row.get("victory_type", "") or "").upper()
    time_win = bool(row.get("time_win", official_win and ("TIME" in vtype)))
    non_time_win = bool(row.get("non_time_win", official_win and not time_win))
    rival_win = bool(row.get("rival_win", official_ended and not official_win))
    t360_cutoff = not official_ended
    vts_rk1 = int(row.get("zero_wonder_vts_rank", 99) or 99) == 1
    return {
        "official_ended": official_ended,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": time_win,
        "rival_win": rival_win,
        "t360_cutoff": t360_cutoff,
        "vts_rk1": vts_rk1,
        "t100_cities": row.get("t100_cities"),
        "t100_workers": row.get("t100_workers"),
        "t200_sci": row.get("t200_sci"),
        "bankrupt_turns": row.get("bankrupt_turns"),
        "cp_leak": max(0, int(row.get("cp_leak", 0) or 0)),
        "forced_probe_actions": max(0, int(row.get("forced_probe_actions", 0) or 0)),
        "apollo_done": row.get("apollo_done_turn") is not None,
        "ss_launched": bool(row.get("ss_launched", False)),
    }


def _summarize_turn0_group(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "official_win_pct": None,
            "non_time_win_pct": None,
            "time_win_pct": None,
            "t360_cutoff_pct": None,
            "rival_win_pct": None,
            "vts_rank1_pct": None,
            "mean_t100_cities": None,
            "mean_t100_workers": None,
            "mean_t200_sci": None,
            "mean_bankrupt_turns": None,
            "apollo_done_count": 0,
            "ss_launched_count": 0,
            "cp_leak_total": 0,
            "forced_probe_actions_total": 0,
        }
    parsed = [_classify_turn0_row(r) for r in rows]

    def _mean_opt(key: str) -> Optional[float]:
        vals = [float(p[key]) for p in parsed if p[key] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n": n,
        "official_win_pct": float(sum(1 for p in parsed if p["official_win"])) / n,
        "non_time_win_pct": float(sum(1 for p in parsed if p["non_time_win"])) / n,
        "time_win_pct": float(sum(1 for p in parsed if p["time_win"])) / n,
        "t360_cutoff_pct": float(sum(1 for p in parsed if p["t360_cutoff"])) / n,
        "rival_win_pct": float(sum(1 for p in parsed if p["rival_win"])) / n,
        "vts_rank1_pct": float(sum(1 for p in parsed if p["vts_rk1"])) / n,
        "mean_t100_cities": _mean_opt("t100_cities"),
        "mean_t100_workers": _mean_opt("t100_workers"),
        "mean_t200_sci": _mean_opt("t200_sci"),
        "mean_bankrupt_turns": _mean_opt("bankrupt_turns"),
        "apollo_done_count": sum(1 for p in parsed if p["apollo_done"]),
        "ss_launched_count": sum(1 for p in parsed if p["ss_launched"]),
        "cp_leak_total": sum(p["cp_leak"] for p in parsed),
        "forced_probe_actions_total": sum(p["forced_probe_actions"] for p in parsed),
    }


def _pair_key(row: Mapping[str, Any]) -> Tuple[str, str, int, int]:
    return (
        str(row.get("difficulty", "unknown")).strip().lower(),
        str(row.get("map", "unknown")).strip(),
        int(row.get("seed", 0) or 0),
        int(row.get("seat", 0) or 0),
    )


def compare_turn0_paired(
    v21_rows: Sequence[Mapping[str, Any]],
    v22_rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Compare paired Turn-0 eval games (`v22 - v21`) with W-L-D & Holm-Bonferroni stats."""
    v21_valid = [r for r in v21_rows if int(r.get("rc", 0) or 0) == 0]
    v22_valid = [r for r in v22_rows if int(r.get("rc", 0) or 0) == 0]

    v21_by_key = {_pair_key(r): r for r in v21_valid}
    v22_by_key = {_pair_key(r): r for r in v22_valid}
    shared_keys = sorted(set(v21_by_key.keys()) & set(v22_by_key.keys()))

    diffs = sorted(
        {str(r.get("difficulty", "unknown")).strip().lower() for r in (v21_valid + v22_valid)}
    )
    groups: List[str] = list(diffs)
    if len(diffs) > 1:
        groups.append("ALL")

    by_difficulty: Dict[str, Any] = {}
    hyp_entries: List[Tuple[str, str, float]] = []  # (diff, metric, raw_p)

    for diff in groups:
        if diff == "ALL":
            g21 = v21_valid
            g22 = v22_valid
            keys = shared_keys
        else:
            g21 = [r for r in v21_valid if str(r.get("difficulty", "")).strip().lower() == diff]
            g22 = [r for r in v22_valid if str(r.get("difficulty", "")).strip().lower() == diff]
            keys = [k for k in shared_keys if k[0] == diff]

        s21 = _summarize_turn0_group(g21)
        s22 = _summarize_turn0_group(g22)

        paired_metrics: Dict[str, Any] = {}
        for m_name in ("official_win", "non_time_win", "vts_rk1"):
            w = l = d = 0
            seed_a: Dict[str, List[float]] = {}
            seed_b: Dict[str, List[float]] = {}
            for k in keys:
                c21 = _classify_turn0_row(v21_by_key[k])
                c22 = _classify_turn0_row(v22_by_key[k])
                b21 = 1.0 if c21[m_name] else 0.0
                b22 = 1.0 if c22[m_name] else 0.0
                sk = f"{k[0]}|{k[1]}|{k[2]}|{k[3]}"
                seed_a[sk] = [b21]
                seed_b[sk] = [b22]
                if b22 > b21:
                    w += 1
                elif b22 < b21:
                    l += 1
                else:
                    d += 1
            wld = stats_ci.paired_wld_summary(w, l, d, n_boot=n_boot, seed=rng_seed)
            ci = stats_ci.paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=n_boot, rng_seed=rng_seed)
            paired_metrics[m_name] = {
                "n_pairs": len(keys),
                "wld": f"{w}-{l}-{d}",
                "wins": w,
                "losses": l,
                "draws": d,
                "delta": ci["delta"] if len(keys) > 0 else None,
                "ci_lo": ci["ci_lo"] if len(keys) > 0 else None,
                "ci_hi": ci["ci_hi"] if len(keys) > 0 else None,
                "elo_delta": wld["elo_delta"] if len(keys) > 0 else None,
                "mcnemar_p": wld["mcnemar_p"] if len(keys) > 0 else None,
                "holm_p": None,
                "bh_q": None,
            }
            if diff != "ALL" and len(keys) > 0 and wld["mcnemar_p"] is not None:
                hyp_entries.append((diff, m_name, float(wld["mcnemar_p"])))

        # Continuous paired deltas (t200_sci, bankrupt_turns)
        cont_deltas: Dict[str, Any] = {}
        for c_key in ("t200_sci", "bankrupt_turns"):
            sa: Dict[str, List[float]] = {}
            sb: Dict[str, List[float]] = {}
            for k in keys:
                va = v21_by_key[k].get(c_key)
                vb = v22_by_key[k].get(c_key)
                if va is not None and vb is not None:
                    sk = f"{k[0]}|{k[1]}|{k[2]}|{k[3]}"
                    sa[sk] = [float(va)]
                    sb[sk] = [float(vb)]
            if sa:
                ci = stats_ci.paired_delta_bootstrap_ci(sa, sb, n_boot=n_boot, rng_seed=rng_seed)
                cont_deltas[c_key] = {
                    "n_pairs": len(sa),
                    "mean_v21": ci["mean_a"],
                    "mean_v22": ci["mean_b"],
                    "delta": ci["delta"],
                    "ci_lo": ci["ci_lo"],
                    "ci_hi": ci["ci_hi"],
                    "significant": ci["significant"],
                }
            else:
                cont_deltas[c_key] = {"n_pairs": 0, "mean_v21": None, "mean_v22": None, "delta": None}

        by_difficulty[diff] = {
            "v21": s21,
            "v22": s22,
            "n_paired": len(keys),
            "paired_binary": paired_metrics,
            "paired_continuous": cont_deltas,
        }

    # Apply Holm-Bonferroni & BH-FDR across all tested (difficulty, binary_metric) hypotheses
    if hyp_entries:
        raw_ps = [e[2] for e in hyp_entries]
        holm_ps = stats_ci.holm_bonferroni_adjust(raw_ps)
        bh_qs = stats_ci.benjamini_hochberg_adjust(raw_ps)
        for (diff, m_name, _), hp, bq in zip(hyp_entries, holm_ps, bh_qs):
            by_difficulty[diff]["paired_binary"][m_name]["holm_p"] = hp
            by_difficulty[diff]["paired_binary"][m_name]["bh_q"] = bq

    return {
        "n_v21_valid": len(v21_valid),
        "n_v22_valid": len(v22_valid),
        "n_paired_total": len(shared_keys),
        "n_hypotheses_adjusted": len(hyp_entries),
        "by_difficulty": by_difficulty,
    }


# ============================================================================
# Side-by-Side v21 vs v22 Comparison & Gate Verdict
# ============================================================================

def _delta_bucket(b21: Mapping[str, Any], b22: Mapping[str, Any]) -> Dict[str, Any]:
    def _sub_opt(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return float(b) - float(a)

    return {
        "v21": dict(b21),
        "v22": dict(b22),
        "delta_legal": int(b22["legal"]) - int(b21["legal"]),
        "delta_shown": int(b22["shown"]) - int(b21["shown"]),
        "delta_selected": int(b22["selected"]) - int(b21["selected"]),
        "delta_executed": int(b22["executed"]) - int(b21["executed"]),
        "delta_truncated_dropped": int(b22["truncated_dropped"]) - int(b21["truncated_dropped"]),
        "delta_accepted_true_but_discarded": (
            int(b22["accepted_true_but_discarded"]) - int(b21["accepted_true_but_discarded"])
        ),
        "delta_emergency_interrupt_discards": (
            int(b22["emergency_interrupt_discards"]) - int(b21["emergency_interrupt_discards"])
        ),
        "delta_shown_over_legal": _sub_opt(b21.get("shown_over_legal"), b22.get("shown_over_legal")),
        "delta_selected_over_shown": _sub_opt(b21.get("selected_over_shown"), b22.get("selected_over_shown")),
        "delta_executed_over_selected": _sub_opt(b21.get("executed_over_selected"), b22.get("executed_over_selected")),
        "delta_executed_over_legal": _sub_opt(b21.get("executed_over_legal"), b22.get("executed_over_legal")),
    }


def compare_v21_vs_v22(
    v21_tel: ArmTelemetry,
    v22_tel: ArmTelemetry,
    *,
    integrity: Mapping[str, Any],
    n_boot: int = 2000,
) -> Dict[str, Any]:
    f21 = compute_arm_funnel(v21_tel)
    f22 = compute_arm_funnel(v22_tel)
    turn0 = compare_turn0_paired(v21_tel.eval_games, v22_tel.eval_games, n_boot=n_boot)

    all_sub_names = sorted(
        set(f21["subsystems"].keys()) | set(f22["subsystems"].keys()),
        key=lambda n: NAME_TO_SUBSYSTEM.get(n, 99),
    )
    sub_deltas = {}
    empty_sub = _finalize_stage_bucket(_empty_stage_bucket(), is_slice=False)
    for name in all_sub_names:
        sub_deltas[name] = _delta_bucket(
            f21["subsystems"].get(name, empty_sub),
            f22["subsystems"].get(name, empty_sub),
        )

    slice_deltas = {
        sl: _delta_bucket(f21["slices"][sl], f22["slices"][sl])
        for sl in CORE_SLICES
    }

    # Gate checks
    t21 = f21["totals"]
    t22 = f22["totals"]
    d21 = f21["diagnostics"]
    d22 = f22["diagnostics"]

    v21_bug_reproduced = bool(
        t21["accepted_true_but_discarded"] > 0
        or t21["emergency_interrupt_discards"] > 0
        or t21["fixd_strip_overrides"] > 0
        or t21["truncated_dropped"] > 0
        or d21["diplomacy"]["int_max_sentinel_kills"] > 0
        or d21["city_combat"]["verb18_mislabeled_kills"] > 0
    )

    checks = {
        "integrity_sha256_ok": bool(integrity.get("ok", False)),
        "weights_sha256_identical": integrity.get("weights_identical") is not False,
        "v21_cp_leak_zero": int(t21["cp_leak"]) == 0 and int(t21["missing_audit_games"]) == 0,
        "v22_cp_leak_zero": int(t22["cp_leak"]) == 0 and int(t22["missing_audit_games"]) == 0,
        "v22_zero_accepted_true_but_discarded": int(t22["accepted_true_but_discarded"]) == 0,
        "v22_zero_emergency_interrupt_discards": int(t22["emergency_interrupt_discards"]) == 0,
        "v22_zero_fixd_strip_overrides": int(t22["fixd_strip_overrides"]) == 0,
        "v22_zero_int_max_sentinel_kills": int(d22["diplomacy"]["int_max_sentinel_kills"]) == 0,
        "v22_zero_verb18_mislabeled_kills": int(d22["city_combat"]["verb18_mislabeled_kills"]) == 0,
        "v22_zero_bootstrap_fallback": int(t22["bootstrap_fallback"]) == 0,
        "v21_bug_reproduced": v21_bug_reproduced,
    }

    reasons: List[str] = []
    if not checks["integrity_sha256_ok"]:
        reasons.append(f"SHA256 integrity failed: {integrity.get('errors')}")
    if not checks["v21_cp_leak_zero"]:
        reasons.append(f"v21 cp_leak={t21['cp_leak']} (missing_audit={t21['missing_audit_games']})")
    if not checks["v22_cp_leak_zero"]:
        reasons.append(f"v22 cp_leak={t22['cp_leak']} (missing_audit={t22['missing_audit_games']})")
    if not checks["v22_zero_accepted_true_but_discarded"]:
        reasons.append(
            f"v22 still has {t22['accepted_true_but_discarded']} accepted=true silent discards "
            f"(emergency={t22['emergency_interrupt_discards']}, fixD={t22['fixd_strip_overrides']})"
        )
    if not checks["v22_zero_int_max_sentinel_kills"]:
        reasons.append(f"v22 still has {d22['diplomacy']['int_max_sentinel_kills']} INT_MAX deal kills")
    if not checks["v22_zero_verb18_mislabeled_kills"]:
        reasons.append(f"v22 still has {d22['city_combat']['verb18_mislabeled_kills']} SUB_CITY_COMBAT verb-18 bugs")
    if not checks["v22_zero_bootstrap_fallback"]:
        reasons.append(f"v22 had {t22['bootstrap_fallback']} silent DefaultBootstrapBrain fallbacks")

    has_data = (
        t21["bank_decisions"] + t21["override_traces"] + t21["funnel_events"] + t21["eval_games_valid"] > 0
        and t22["bank_decisions"] + t22["override_traces"] + t22["funnel_events"] + t22["eval_games_valid"] > 0
    )

    if not checks["integrity_sha256_ok"] or not checks["v21_cp_leak_zero"] or not checks["v22_cp_leak_zero"]:
        verdict = "FAIL_INTEGRITY"
    elif not has_data:
        verdict = "INCOMPLETE_DATA"
        reasons.append("Missing telemetry data on one or both arms.")
    elif not (
        checks["v22_zero_accepted_true_but_discarded"]
        and checks["v22_zero_int_max_sentinel_kills"]
        and checks["v22_zero_verb18_mislabeled_kills"]
        and checks["v22_zero_bootstrap_fallback"]
    ):
        verdict = "FAIL_V22_ENGINE_BUGS_REMAIN"
    else:
        verdict = "PASS_V22_CLEAN"
        if v21_bug_reproduced:
            reasons.append("v21 engine bugs reproduced and eliminated in v22 with cp_leak=0.")
        else:
            reasons.append("v22 verified clean with cp_leak=0 and zero silent overrides.")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "checks": checks,
        "integrity": dict(integrity),
        "v21": f21,
        "v22": f22,
        "subsystem_comparison": sub_deltas,
        "slice_comparison": slice_deltas,
        "turn0_paired": turn0,
    }


# ============================================================================
# Markdown Report Renderer
# ============================================================================

def render_markdown_report(report: Mapping[str, Any]) -> str:
    integ = report["integrity"]
    t21 = report["v21"]["totals"]
    t22 = report["v22"]["totals"]
    d21 = report["v21"]["diagnostics"]
    d22 = report["v22"]["diagnostics"]

    lines: List[str] = [
        f"# Frozen Arm D `v21` vs `v22` 4-Stage Action Funnel & Paired Turn-0 Report",
        "",
        f"**Verdict:** `{report['verdict']}`  ",
        f"**Reasons:** {'; '.join(report['reasons']) or 'OK'}",
        "",
        "## 1. Binary & Frozen-Weights Integrity Verification",
        "",
        "| Check | `v21` | `v22` | Status |",
        "|---|---:|---:|:---:|",
        f"| Binary SHA256 | `{(integ.get('v21_binary_sha256') or 'n/a')[:16]}` | `{(integ.get('v22_binary_sha256') or 'n/a')[:16]}` | {'DISTINCT' if integ.get('binaries_distinct') else str(integ.get('binaries_distinct'))} |",
        f"| Frozen Weights SHA256 | `{(integ.get('v21_weights_sha256') or 'n/a')[:16]}` | `{(integ.get('v22_weights_sha256') or 'n/a')[:16]}` | {'IDENTICAL' if integ.get('weights_identical') else str(integ.get('weights_identical'))} |",
        f"| `cp_leak` (strict 0) | `{t21['cp_leak']}` | `{t22['cp_leak']}` | {'PASS' if (t21['cp_leak'] == 0 and t22['cp_leak'] == 0) else 'FAIL'} |",
        f"| `forced_probe_actions` (separate) | `{t21['forced_probe_actions']}` | `{t22['forced_probe_actions']}` | INFO |",
        f"| `accepted_true_but_discarded` | `{t21['accepted_true_but_discarded']}` (emerg=`{t21['emergency_interrupt_discards']}`, fixD=`{t21['fixd_strip_overrides']}`) | `{t22['accepted_true_but_discarded']}` (emerg=`{t22['emergency_interrupt_discards']}`, fixD=`{t22['fixd_strip_overrides']}`) | {'PASS' if t22['accepted_true_but_discarded'] == 0 else 'FAIL'} |",
        f"| `truncated_dropped` (`K > 64`) | `{t21['truncated_dropped']}` | `{t22['truncated_dropped']}` | INFO |",
        f"| `RivalDealAI INT_MAX` kills | `{d21['diplomacy']['int_max_sentinel_kills']}` | `{d22['diplomacy']['int_max_sentinel_kills']}` | {'PASS' if d22['diplomacy']['int_max_sentinel_kills'] == 0 else 'FAIL'} |",
        f"| `SUB_CITY_COMBAT` verb-18 bugs | `{d21['city_combat']['verb18_mislabeled_kills']}` | `{d22['city_combat']['verb18_mislabeled_kills']}` | {'PASS' if d22['city_combat']['verb18_mislabeled_kills'] == 0 else 'FAIL'} |",
        "",
        "## 2. Core Subsystem 4-Stage Funnel (`legal -> shown -> selected -> executed`)",
        "",
        "| Subsystem | Arm | Legal | Shown | Drop (`K>64`/Sent) | Selected | Executed | Silent Discard (`acc=T`) | Reject | Exec/Sel |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sub_name, cmp in report["subsystem_comparison"].items():
        for arm_lbl in ("v21", "v22"):
            b = cmp[arm_lbl]
            drop = int(b["truncated_dropped"]) + int(b["sentinel_pruned"])
            lines.append(
                f"| `{sub_name}` | `{arm_lbl}` | {b['legal']} | {b['shown']} | {drop} | "
                f"{b['selected']} | {b['executed']} | {b['accepted_true_but_discarded']} | "
                f"{b['rejected_explicit']} | {fmt_pct(b['executed_over_selected'])} |"
            )

    lines.extend(
        [
            "",
            "## 3. Focused Action Slices (`SPACE`, `SCIENTIST_STAFF`, `TR_RELOCATE`, `DIPLO_LUXURY`, `CITY_COMBAT_LETHAL`)",
            "",
            "| Slice | Arm | Legal | Shown | Selected | Executed | Silent Discard | Sel/Shown | Exec/Sel | Exec/Legal |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sl_name, cmp in report["slice_comparison"].items():
        for arm_lbl in ("v21", "v22"):
            b = cmp[arm_lbl]
            lines.append(
                f"| `{sl_name}` | `{arm_lbl}` | {b['legal']} | {b['shown']} | "
                f"{b['selected']} | {b['executed']} | {b['accepted_true_but_discarded']} | "
                f"{fmt_pct(b['selected_over_shown'])} | {fmt_pct(b['executed_over_selected'])} | "
                f"{fmt_pct(b['executed_over_legal'])} |"
            )

    # Space telemetry reconciliation & TR_RELOCATE conditional rate
    sp21 = d21["space_reconciliation"]
    sp22 = d22["space_reconciliation"]
    tr21 = d21["trade_route"]
    tr22 = d22["trade_route"]
    lines.extend(
        [
            "",
            "## 4. Telemetry Reconciliation (`TR_RELOCATE` & `SS_PARTS_ADDED` False-Positive Audit)",
            "",
            "| Metric | `v21` | `v22` |",
            "|---|---:|---:|",
            f"| `TR_RELOCATE` when active route legal | {fmt_pct(tr21['reloc_when_active_rate'])} ({tr21['reloc_when_active_legal']}/{tr21['both_active_and_reloc_legal']}) | {fmt_pct(tr22['reloc_when_active_rate'])} ({tr22['reloc_when_active_legal']}/{tr22['both_active_and_reloc_legal']}) |",
            f"| `TR_RELOCATE` overall | {fmt_pct(tr21['overall_reloc_rate'])} ({tr21['overall_reloc_selected']}/{tr21['overall_tr_decisions']}) | {fmt_pct(tr22['overall_reloc_rate'])} ({tr22['overall_reloc_selected']}/{tr22['overall_tr_decisions']}) |",
            f"| `GP_SPACESHIP` true adds (`verb=59, f0≈4.0`) | {sp21['gp_ss_add_true']} | {sp22['gp_ss_add_true']} |",
            f"| `GP_HURRY` World Wonder false pos (`verb=59, f0≈9.8`) | {sp21['gp_hurry_ww_false_pos']} | {sp22['gp_hurry_ww_false_pos']} |",
            f"| `GP_SS_MOVE` step false pos (`verb=57, f0≈3.8`) | {sp21['gp_ss_move_false_pos']} | {sp22['gp_ss_move_false_pos']} |",
            f"| Legacy `eval_games` `ss_picked/offered` (`ss_added_legacy`) | {sp21['eval_ss_picked']}/{sp21['eval_ss_offered']} ({sp21['eval_ss_parts_added_legacy']}) | {sp22['eval_ss_picked']}/{sp22['eval_ss_offered']} ({sp22['eval_ss_parts_added_legacy']}) |",
        ]
    )

    t0 = report["turn0_paired"]
    if t0["n_v21_valid"] > 0 or t0["n_v22_valid"] > 0:
        lines.extend(
            [
                "",
                f"## 5. Paired Turn-0 Validation (Unassisted Non-Time / Time / T360 Cutoffs; Paired N={t0['n_paired_total']})",
                "",
                "| Difficulty | Arm | N | Off Non-Time% | Off Time% | T360 Cutoff% | VTS Rk1% | T200 Sci | BankrT | cp_leak | Paired W-L-D (OffWin / NonTime) | McNemar p (Holm p) |",
                "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for diff, blk in t0["by_difficulty"].items():
            for arm_lbl in ("v21", "v22"):
                s = blk[arm_lbl]
                if arm_lbl == "v22":
                    ow = blk["paired_binary"]["official_win"]
                    nt = blk["paired_binary"]["non_time_win"]
                    wld_str = f"Off `{ow['wld']}` / NT `{nt['wld']}`"
                    p_str = (
                        f"Off `{fmt_num(ow['mcnemar_p'], 4)}` (`{fmt_num(ow['holm_p'], 4)}`) / "
                        f"NT `{fmt_num(nt['mcnemar_p'], 4)}` (`{fmt_num(nt['holm_p'], 4)}`)"
                    )
                else:
                    wld_str = "baseline"
                    p_str = "-"
                lines.append(
                    f"| `{diff}` | `{arm_lbl}` | {s['n']} | {fmt_pct(s['non_time_win_pct'])} | "
                    f"{fmt_pct(s['time_win_pct'])} | {fmt_pct(s['t360_cutoff_pct'])} | "
                    f"{fmt_pct(s['vts_rank1_pct'])} | {fmt_num(s['mean_t200_sci'], 1)} | "
                    f"{fmt_num(s['mean_bankrupt_turns'], 1)} | {s['cp_leak_total']} | "
                    f"{wld_str} | {p_str} |"
                )

    return "\n".join(lines) + "\n"


# ============================================================================
# Save-Bank & Paired Execution Plan Builders (--dry-run / --run-local / --run-fleet)
# ============================================================================

def load_save_entries(
    *,
    save_bank: Optional[Path] = None,
    explicit_saves: Sequence[Path] = (),
    difficulties: Sequence[str] = ("king", "deity"),
    max_saves: int = 12,
) -> List[Dict[str, Any]]:
    """Resolve paired `.Civ5Save` entries from manifest JSON or explicit paths."""
    want_diffs = {d.strip().lower() for d in difficulties if d.strip()}
    entries: List[Dict[str, Any]] = []
    for p in explicit_saves:
        entries.append(
            {
                "save_id": p.stem,
                "save_path": str(p),
                "seed": 890001,
                "difficulty": "king",
                "handicap": "HANDICAP_KING",
                "map": "Pangaea.lua",
                "save_t": 0,
            }
        )
    if save_bank is not None and save_bank.is_file():
        raw = json.loads(save_bank.read_text(encoding="utf-8"))
        items = raw.get("saves", raw) if isinstance(raw, dict) else raw
        if isinstance(items, list):
            for idx, it in enumerate(items):
                if not isinstance(it, Mapping):
                    continue
                diff = str(it.get("difficulty", it.get("diff", "king"))).strip().lower()
                if want_diffs and diff not in want_diffs:
                    continue
                sf = it.get("save_path") or it.get("save_file") or ""
                if sf and not Path(sf).is_absolute():
                    for cand in (save_bank.parent / sf, save_bank.parent / "saves" / sf):
                        if cand.exists():
                            sf = str(cand)
                            break
                entries.append(
                    {
                        "save_id": str(it.get("save_id", it.get("tag", f"save_{idx:03d}"))),
                        "save_path": str(sf),
                        "seed": int(it.get("seed", 890001 + idx) or (890001 + idx)),
                        "difficulty": diff,
                        "handicap": DIFFICULTY_TO_HANDICAP.get(diff, str(it.get("oh", "HANDICAP_KING"))),
                        "map": str(it.get("map", "Pangaea.lua")),
                        "save_t": int(it.get("save_t", 0) or 0),
                    }
                )
    if max_saves > 0:
        entries = entries[:max_saves]
    return entries


def build_save_replay_command(
    *,
    binary: str,
    db_path: str,
    lua_root: str,
    weights: str,
    save_entry: Mapping[str, Any],
    out_dir: Path,
    replay_turns: int,
    temp: float = 0.0,
    feat_schema: int = 2,
) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """Build exact headless command & env for one paired save replay with override tracing."""
    sid = str(save_entry["save_id"])
    gdir = out_dir / sid
    local_db = gdir / "equal.db"
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"
    audit_path = gdir / "audit.json"
    fct1_path = gdir / "g.fct1"
    trace_path = gdir / "override_trace.jsonl"

    # With --load-save, civ5-headless interprets --turns as additional turns from save_t.
    has_save = bool(save_entry.get("save_path"))
    run_turns = int(replay_turns) if has_save else (int(save_entry.get("save_t", 0) or 0) + int(replay_turns))
    lua_root_p = Path(lua_root)
    lua_flags: List[str] = []
    for _sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        if (lua_root_p / _sub).is_dir():
            lua_flags.extend(["--scripts", str(lua_root_p / _sub)])
    if not lua_flags and lua_root:
        lua_flags = ["--scripts", str(lua_root)]
    cmd = [
        binary,
        "--db", str(local_db),
        "--text-db", "",
        "--logs", "",
        *lua_flags,
        "--map", str(save_entry.get("map", "Pangaea.lua")),
        "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE",
        "--players", "6",
        "--turns", str(run_turns),
        "--seed", str(int(save_entry.get("seed", 890001))),
        "--summary", str(sum_csv),
        "--events", str(ev_csv),
        "--wars", str(wars_csv),
    ]
    if has_save:
        cmd.extend(["--load-save", str(save_entry["save_path"])])

    env = {
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": str(weights),
        "CIV5_FC_FEAT_SCHEMA": str(int(feat_schema)),
        "CIV5_FC_TEMP": f"{float(temp):.3f}",
        "CIV5_FC_MACRO_EPS": "0.0",
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_TRACE_OVERRIDES": "1",
        "CIV5_FC_TRACE_OVERRIDES_PATH": str(trace_path),
        "CIV5_FC_AUDIT_PATH": str(audit_path),
        "CIV5_FC_FCT1_PATH": str(fct1_path),
    }
    handicap = str(save_entry.get("handicap", "HANDICAP_PRINCE"))
    if handicap != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    artifacts = {
        "work_dir": str(gdir),
        "local_db": str(local_db),
        "summary_csv": str(sum_csv),
        "events_csv": str(ev_csv),
        "audit_json": str(audit_path),
        "fct1_path": str(fct1_path),
        "trace_jsonl": str(trace_path),
    }
    return cmd, env, artifacts


def build_turn0_command(
    *,
    use_fleet: bool,
    arm_label: str,
    binary: str,
    weights: str,
    db_path: str,
    lua_root: str,
    difficulties: Sequence[str],
    maps: Sequence[str],
    seed_start: int,
    n_seeds: int,
    turns: int,
    temp: float,
    feat_schema: int,
    out_dir: Path,
    vms: int = 3,
    workers: int = 8,
) -> List[str]:
    diff_str = ",".join(difficulties)
    map_str = ",".join(maps)
    if use_fleet:
        return [
            sys.executable,
            str(SCRIPTS_DIR / "fc_eval_fleet.py"),
            "--mode", "sealed",
            "--binary", binary,
            "--db-path", db_path,
            "--lua-root", lua_root,
            "--checkpoint", weights,
            "--tag", f"frozen_armD_{arm_label}_turn0",
            "--difficulties", diff_str,
            "--maps", map_str,
            "--seed-start", str(int(seed_start)),
            "--n-seeds", str(int(n_seeds)),
            "--turns", str(int(turns)),
            "--temp", f"{float(temp):.3f}",
            "--feat-schema", str(int(feat_schema)),
            "--vms", str(int(vms)),
            "--strict-zero-leak",
            "--out-dir", str(out_dir),
        ]
    return [
        sys.executable,
        str(SCRIPTS_DIR / "fc_eval.py"),
        "--mode", "sealed",
        "--binary", binary,
        "--db-path", db_path,
        "--lua-root", lua_root,
        "--checkpoint", weights,
        "--tag", f"frozen_armD_{arm_label}_turn0",
        "--difficulties", diff_str,
        "--maps", map_str,
        "--seed-start", str(int(seed_start)),
        "--n-seeds", str(int(n_seeds)),
        "--turns", str(int(turns)),
        "--temp", f"{float(temp):.3f}",
        "--feat-schema", str(int(feat_schema)),
        "--workers", str(int(workers)),
        "--work-dir", str(out_dir / "work"),
        "--out-dir", str(out_dir),
    ]


def build_execution_plan(args: argparse.Namespace) -> Dict[str, Any]:
    """Build & validate full dry-run/live execution manifest without launching anything."""
    difficulties = [d.strip().lower() for d in str(args.difficulties).split(",") if d.strip()]
    maps = [m.strip() for m in str(args.maps).split(",") if m.strip()]
    hygiene = check_seed_hygiene(args.seed_start, args.n_seeds, allow_sealed=bool(args.allow_sealed))

    integrity = verify_frozen_ab_integrity(
        v21_binary=args.v21_binary,
        v22_binary=args.v22_binary,
        weights=args.weights,
        v21_binary_sha256=args.v21_binary_sha256,
        v22_binary_sha256=args.v22_binary_sha256,
        v21_weights_sha256=args.v21_weights_sha256,
        v22_weights_sha256=args.v22_weights_sha256,
        require_files_exist=bool(args.run_local),
        allow_identical_binaries=bool(args.allow_identical_binaries),
        strict=True,
    )

    out_root = Path(args.out_dir)
    save_entries = load_save_entries(
        save_bank=(Path(args.save_bank) if args.save_bank else None),
        explicit_saves=[Path(p) for p in (args.save or [])],
        difficulties=difficulties,
        max_saves=int(args.max_saves),
    )

    phase_a_commands: Dict[str, List[Dict[str, Any]]] = {"v21": [], "v22": []}
    if not args.skip_save_replay:
        for arm_lbl, bin_path in (("v21", args.v21_binary), ("v22", args.v22_binary)):
            for se in save_entries:
                cmd, env, arts = build_save_replay_command(
                    binary=bin_path,
                    db_path=args.db_path,
                    lua_root=args.lua_root,
                    weights=args.weights,
                    save_entry=se,
                    out_dir=out_root / arm_lbl / "save_replays",
                    replay_turns=int(args.replay_turns),
                    temp=float(args.temp),
                    feat_schema=int(args.feat_schema),
                )
                phase_a_commands[arm_lbl].append(
                    {"save_id": se["save_id"], "cmd": cmd, "env": env, "artifacts": arts}
                )

    phase_b_commands: Dict[str, List[str]] = {}
    if not args.skip_turn0:
        for arm_lbl, bin_path in (("v21", args.v21_binary), ("v22", args.v22_binary)):
            phase_b_commands[arm_lbl] = build_turn0_command(
                use_fleet=bool(args.run_fleet),
                arm_label=arm_lbl,
                binary=bin_path,
                weights=args.weights,
                db_path=args.db_path,
                lua_root=args.lua_root,
                difficulties=difficulties,
                maps=maps,
                seed_start=int(args.seed_start),
                n_seeds=int(args.n_seeds),
                turns=int(args.turns),
                temp=float(args.temp),
                feat_schema=int(args.feat_schema),
                out_dir=out_root / arm_lbl / "turn0",
                vms=int(args.vms),
                workers=int(args.workers),
            )

    return {
        "mode": "dry_run" if args.dry_run else ("run_fleet" if args.run_fleet else "run_local"),
        "integrity": integrity,
        "seed_hygiene": hygiene,
        "config": {
            "difficulties": difficulties,
            "maps": maps,
            "seed_start": int(args.seed_start),
            "n_seeds": int(args.n_seeds),
            "turns": int(args.turns),
            "replay_turns": int(args.replay_turns),
            "temp": float(args.temp),
            "feat_schema": int(args.feat_schema),
            "trace_overrides": True,
            "strict_zero_cp_leak": True,
        },
        "phase_a_save_replays": {
            "n_saves": len(save_entries),
            "arms": phase_a_commands,
        },
        "phase_b_turn0": {
            "enabled": not args.skip_turn0,
            "arms": phase_b_commands,
        },
    }


def _exec_save_replay_job(job: Mapping[str, Any], db_path: str, timeout_s: int = 600) -> Dict[str, Any]:
    arts = job["artifacts"]
    wdir = Path(arts["work_dir"])
    wdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(db_path, arts["local_db"])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env.update(job["env"])
    t0 = time.monotonic()
    proc = subprocess.run(
        job["cmd"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return {
        "save_id": job["save_id"],
        "rc": int(proc.returncode),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "artifacts": arts,
    }


def execute_live_plan(plan: Mapping[str, Any], args: argparse.Namespace) -> Tuple[Path, Path]:
    out_root = Path(args.out_dir)
    for arm_lbl in ("v21", "v22"):
        jobs = plan["phase_a_save_replays"]["arms"].get(arm_lbl, [])
        if jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
                futs = [ex.submit(_exec_save_replay_job, j, args.db_path) for j in jobs]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if res["rc"] != 0:
                        raise RuntimeError(f"Save replay failed ({arm_lbl} {res['save_id']} rc={res['rc']})")

    if plan["phase_b_turn0"]["enabled"]:
        for arm_lbl in ("v21", "v22"):
            cmd = plan["phase_b_turn0"]["arms"][arm_lbl]
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC_ROOT)
            env["CIV5_FC_TRACE_OVERRIDES"] = "1"
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Turn-0 eval failed for {arm_lbl} (rc={proc.returncode})")

    return out_root / "v21", out_root / "v22"


# ============================================================================
# CLI Entry Point
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Frozen Arm D v21 vs v22 4-Stage Action Funnel & Paired Turn-0 Validator"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--parse-only", action="store_true", help="Offline analysis of existing logs/traces/eval JSONLs")
    mode.add_argument("--dry-run", action="store_true", help="Validate config/SHA256/seed hygiene without launching runs")
    mode.add_argument("--run-local", action="store_true", help="Execute paired save replays and/or Turn-0 locally")
    mode.add_argument("--run-fleet", action="store_true", help="Dispatch paired Turn-0 eval via fc_eval_fleet.py")

    # Binary & frozen weights identity
    ap.add_argument("--v21-binary", default=DEFAULT_V21_BIN)
    ap.add_argument("--v22-binary", default=DEFAULT_V22_BIN)
    ap.add_argument("--weights", default=DEFAULT_ARM_D_WEIGHTS, help="Frozen Arm D .cvfc weights path")
    ap.add_argument("--v21-binary-sha256", default="")
    ap.add_argument("--v22-binary-sha256", default="")
    ap.add_argument("--v21-weights-sha256", default="")
    ap.add_argument("--v22-weights-sha256", default="")
    ap.add_argument("--allow-identical-binaries", action="store_true")

    # Offline parse inputs
    ap.add_argument("--v21-dir", default="", help="Directory containing v21 telemetry (.npz/.fct1/.jsonl/audit)")
    ap.add_argument("--v22-dir", default="", help="Directory containing v22 telemetry (.npz/.fct1/.jsonl/audit)")
    ap.add_argument("--v21-npz", action="append", default=[])
    ap.add_argument("--v22-npz", action="append", default=[])
    ap.add_argument("--v21-fct1", action="append", default=[])
    ap.add_argument("--v22-fct1", action="append", default=[])
    ap.add_argument("--v21-trace", action="append", default=[])
    ap.add_argument("--v22-trace", action="append", default=[])
    ap.add_argument("--v21-eval", action="append", default=[])
    ap.add_argument("--v22-eval", action="append", default=[])
    ap.add_argument("--v21-audit", action="append", default=[])
    ap.add_argument("--v22-audit", action="append", default=[])

    # Paired save replay & Turn-0 parameters
    ap.add_argument("--save-bank", default=DEFAULT_SAVE_BANK)
    ap.add_argument("--save", action="append", default=[], help="Explicit .Civ5Save path(s) for paired replay")
    ap.add_argument("--max-saves", type=int, default=12)
    ap.add_argument("--replay-turns", type=int, default=30)
    ap.add_argument("--skip-save-replay", action="store_true")
    ap.add_argument("--skip-turn0", action="store_true")
    ap.add_argument("--difficulties", default="king,deity")
    ap.add_argument("--maps", default=",".join(DEFAULT_MAPS))
    ap.add_argument("--seed-start", type=int, default=897401)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--vms", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-sealed", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)

    # Output options
    ap.add_argument("--out-dir", default="runs/v21_vs_v22_funnel")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    ap.add_argument("--fail-on-error", action="store_true", help="Return exit code 2 unless verdict == PASS_V22_CLEAN")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # Default to --parse-only if neither dry-run nor live execution flag is set
    if not (args.parse_only or args.dry_run or args.run_local or args.run_fleet):
        args.parse_only = True

    out_dir = Path(args.out_dir)

    if args.dry_run:
        plan = build_execution_plan(args)
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_json = Path(args.json_out) if args.json_out else (out_dir / "dry_run_plan.json")
        plan_json.parent.mkdir(parents=True, exist_ok=True)
        plan_json.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        md_lines = [
            "# Frozen Arm D `v21` vs `v22` Dry-Run Plan",
            "",
            f"- Integrity OK: `{plan['integrity']['ok']}`",
            f"- Frozen Weights: `{plan['integrity']['weights']}` (SHA256: `{(plan['integrity']['v21_weights_sha256'] or 'unverified')[:16]}`)",
            f"- `v21` Binary: `{plan['integrity']['v21_binary']}` (SHA256: `{(plan['integrity']['v21_binary_sha256'] or 'unverified')[:16]}`)",
            f"- `v22` Binary: `{plan['integrity']['v22_binary']}` (SHA256: `{(plan['integrity']['v22_binary_sha256'] or 'unverified')[:16]}`)",
            f"- Seed Hygiene: `{plan['seed_hygiene']['seed_start']}..{plan['seed_hygiene']['seed_end']}` (sealed_overlap=`{plan['seed_hygiene']['sealed_overlap']}`)",
            f"- Phase A Paired Save Replays: `{plan['phase_a_save_replays']['n_saves']}` saves x 2 binaries (`CIV5_FC_TRACE_OVERRIDES=1`)",
            f"- Phase B Paired Turn-0 Maps: `{plan['config']['difficulties']}` x `{plan['config']['n_seeds']}` seeds x `{plan['config']['turns']}T`",
        ]
        md_text = "\n".join(md_lines) + "\n"
        if args.md_out:
            mp = Path(args.md_out)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md_text, encoding="utf-8")
        print(json.dumps(plan, indent=2) if args.json else md_text)
        return 0

    v21_dir: Optional[Path] = Path(args.v21_dir) if args.v21_dir else None
    v22_dir: Optional[Path] = Path(args.v22_dir) if args.v22_dir else None

    if args.run_local or args.run_fleet:
        plan = build_execution_plan(args)
        v21_dir, v22_dir = execute_live_plan(plan, args)

    v21_tel = load_arm_telemetry(
        "v21",
        arm_dir=v21_dir,
        npz_paths=[Path(p) for p in args.v21_npz],
        fct1_paths=[Path(p) for p in args.v21_fct1],
        trace_paths=[Path(p) for p in args.v21_trace],
        eval_paths=[Path(p) for p in args.v21_eval],
        audit_paths=[Path(p) for p in args.v21_audit],
    )
    v22_tel = load_arm_telemetry(
        "v22",
        arm_dir=v22_dir,
        npz_paths=[Path(p) for p in args.v22_npz],
        fct1_paths=[Path(p) for p in args.v22_fct1],
        trace_paths=[Path(p) for p in args.v22_trace],
        eval_paths=[Path(p) for p in args.v22_eval],
        audit_paths=[Path(p) for p in args.v22_audit],
    )

    integrity = verify_frozen_ab_integrity(
        v21_binary=args.v21_binary,
        v22_binary=args.v22_binary,
        weights=args.weights,
        v21_binary_sha256=args.v21_binary_sha256,
        v22_binary_sha256=args.v22_binary_sha256,
        v21_weights_sha256=args.v21_weights_sha256,
        v22_weights_sha256=args.v22_weights_sha256,
        v21_eval_rows=v21_tel.eval_games,
        v22_eval_rows=v22_tel.eval_games,
        require_files_exist=False,
        allow_identical_binaries=bool(args.allow_identical_binaries),
        strict=False,
    )

    report = compare_v21_vs_v22(v21_tel, v22_tel, integrity=integrity, n_boot=int(args.n_boot))
    md_text = render_markdown_report(report)

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md_text, encoding="utf-8")

    print(json.dumps(report, indent=2) if args.json else md_text)

    if args.fail_on_error and report["verdict"] != "PASS_V22_CLEAN":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
