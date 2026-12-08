"""PureCivFormer & DeepSetsPoolNet BC Warm-Start Trainer + Epoch-1 Attention-Wakeup Gate.

Implements behavioral cloning warm-start for `PureCivFormer` (`docs/full_control_mode_spec.md`):
  - Dual data ingestion:
      1. `FCT1` deduplicated binary trajectory shards (`read_fct1_shard` / `write_fct1_shard`,
         supporting raw `.fct1` and `.fct1.zst` when `zstandard` is installed).
      2. JSONL BC records (`CIV5_FC_RECORD_BC_PATH` from `CivFC::BCActionRecorder::Record`).
  - Square-root domain-balanced minibatch sampling (`p_d ∝ N_d^0.45`, with per-domain batch floor).
  - Macro Wonder-scrubbing (`w = 0.1` when `num_cities < 4` or `num_wonders_owned >= 2`),
    strategic macro domain weights (`1.5x` high-leverage macro vs `1.0x`), domain-specific
    label smoothing (`0.02` clean macro / `0.05` micro / `0.10` diplo), and clipped AWBC
    (`clip(exp(A / beta), 0.25, 3.0)` with auto-beta for `ESS >= 0.50` on macro domains).
  - Full auxiliary losses (`0.25` total weight: `0.15` HL-Gauss critics + rank, `0.05`
    victory-clock/win-type/VTS/plan, `0.05` per-entity survival/threat) + `0.10` BC-only
    15% masked-entity feature reconstruction, with backprop enabled into the World Encoder
    from step 1.
  - Anti-collapse regularization: within-type entity slot permutation (remapping `cand_ptr`
    and `world_rel`), world-token dropout, and candidate-feature dropout.
  - Post-BC per-domain temperature calibration (`calibrate_domain_temperatures`), folding
    `1 / T_d` directly into `model.domain_temp_scale`.
  - Automatic Epoch-1 Attention-Wakeup Gate (`check_attention_wakeup_gates`) measuring:
      - `world_ablation_flip_pct` & `mean_abs_logit_diff` (target >= 20%, hard alarm < 10%)
      - `world_shuffle_flip_pct` (target >= 15%, hard alarm < 8%)
      - Normalized per-head attention entropy (target 0.30..0.85, max `[EMP]` mass <= 0.90)
      - Spatial bias `std` (target > 0.10, hard alarm < 0.03) and distance-decay fraction
      - Per-domain Top-1 accuracy, unweighted macro Top-1 accuracy, legal accuracy, and ECE.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import random
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    D_ACT_IN,
    D_CAND_IN,
    D_WORLD_IN,
    L_WORLD,
    N_ENTITY_AUX_TARGETS,
    N_FINAL_RANKS,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    N_WIN_TYPES,
    NON_SPATIAL_REL_SENTINEL,
    SUBSYSTEM_NAMES,
    WORLD_SLOT_EMP,
    WORLD_SLOT_MEM,
    WORLD_SLOT_PLAN,
    WORLD_TYPE_RANGES,
    DeepSetsPoolNet,
    PureCivFormer,
    _CivFormerBase,
    hl_gauss_loss,
    offset_xy_to_axial_qr,
)


# ============================================================================
# Domain Metadata & BC Hyperparameter Tables (Section 3.2 & 3.3)
# ============================================================================

SUBSYSTEM_NAME_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(SUBSYSTEM_NAMES)}

# High-leverage macro domains (w_d = 1.5, eligible for AWBC & macro filtering)
MACRO_DOMAIN_IDS: Tuple[int, ...] = (
    0,   # SUB_RESEARCH
    1,   # SUB_CITY_PRODUCTION
    5,   # SUB_CITY_CONQUEST
    6,   # SUB_POLICY_CIVICS
    7,   # SUB_RELIGION
    9,   # SUB_SETTLER_WORKER
    12,  # SUB_DIPLOMACY_PROACTIVE
)

HIGH_LEVERAGE_DOMAINS: Tuple[int, ...] = (0, 1, 5, 6, 9, 12)
COMBAT_DOMAIN_IDS: Tuple[int, ...] = (4, 10, 11)  # SUB_CITY_COMBAT, SUB_MILITARY_OP, SUB_UNIT_ORDER

# Domain-specific label smoothing (Section 3.2):
#   0.02 clean macro | 0.05 micro/combat | 0.10 noisy diplo/trade/espionage
DOMAIN_LABEL_SMOOTHING: Tuple[float, ...] = (
    0.02,  # 0  SUB_RESEARCH
    0.02,  # 1  SUB_CITY_PRODUCTION
    0.05,  # 2  SUB_CITY_CITIZENS
    0.05,  # 3  SUB_CITY_PURCHASE
    0.05,  # 4  SUB_CITY_COMBAT
    0.02,  # 5  SUB_CITY_CONQUEST
    0.02,  # 6  SUB_POLICY_CIVICS
    0.02,  # 7  SUB_RELIGION
    0.10,  # 8  SUB_TRADE_ROUTE
    0.05,  # 9  SUB_SETTLER_WORKER
    0.05,  # 10 SUB_MILITARY_OP
    0.05,  # 11 SUB_UNIT_ORDER
    0.10,  # 12 SUB_DIPLOMACY_PROACTIVE
    0.10,  # 13 SUB_ESPIONAGE_CONGRESS
    0.05,  # 14 SUB_GREAT_PEOPLE
)
assert len(DOMAIN_LABEL_SMOOTHING) == N_SUBSYSTEMS

DOMAIN_LOSS_WEIGHTS: Tuple[float, ...] = tuple(
    1.5 if i in HIGH_LEVERAGE_DOMAINS else 1.0 for i in range(N_SUBSYSTEMS)
)

# Permutable non-special world slot ranges (for within-type permutation invariance)
PERMUTABLE_SLOT_RANGES: Tuple[Tuple[int, int], ...] = tuple(
    (start, end) for (_, start, end) in WORLD_TYPE_RANGES if start >= 3 and (end - start) > 1
)

# FCT1 Binary Trajectory Shard Format Constants
FCT1_MAGIC: bytes = b"FCT1"
FCT1_VERSION: int = 1
FCT1_HEADER_FMT: str = "<4s7I"
FCT1_HEADER_BYTES: int = struct.calcsize(FCT1_HEADER_FMT)
FCT1_EPOCH_META_FMT: str = "<QIi2f2h3f3h"  # epoch_id, game_id, turn, v_win, v_shape, rank, win_type, clock, vts25, vts50, plan, num_cities, num_wonders
FCT1_DEC_META_FMT: str = "<I4Bf"          # epoch_idx, sub_id, chosen_idx, k_cands, is_wonder, return_lambda


# ============================================================================
# Canonical In-Memory Data Structures (Epoch Snapshots + Decisions)
# ============================================================================

@dataclass
class WorldEpochRecord:
    """One deduplicated dirty-epoch world snapshot (`L=64` strict human-FoW tokens)."""

    epoch_id: int
    game_id: int
    turn: int
    world_feat: np.ndarray      # [64, 24] float32
    world_type: np.ndarray      # [64] int64
    world_mask: np.ndarray      # [64] bool
    world_hex_qr: np.ndarray    # [64, 2] int32
    world_rel: np.ndarray       # [64, 64] uint8
    target_v_win: float = 0.0
    target_v_shape: float = 0.0
    target_rank: int = -1       # 0..5 or -1 ignore
    target_win_type: int = -1   # 0..4 or -1 ignore
    target_clock: float = -1.0  # >=0 valid, <0 ignore
    target_vts_t25: float = -1.0
    target_vts_t50: float = -1.0
    target_plan: int = -1       # 0..9 or -1 ignore
    num_cities: int = 4
    num_wonders_owned: int = 0
    target_ent_aux: Optional[np.ndarray] = None  # [64, 4] int8 (-1=ignore, 0/1=label)


@dataclass
class DecisionRecord:
    """One Full-Control decision pointing to a `WorldEpochRecord` index."""

    epoch_idx: int
    sub_id: int
    chosen_idx: int
    cand_feat: np.ndarray       # [K, 16] float32
    cand_verb: np.ndarray       # [K] int64 (0..63)
    cand_ptr: np.ndarray        # [K] int64 (-1..63)
    cand_rel_qr: np.ndarray     # [K, 2] int32
    act_feat: np.ndarray        # [16] float32
    act_qr: np.ndarray          # [2] int32
    is_wonder_choice: bool = False
    return_lambda: float = 0.0
    has_return: bool = False


class PureCivFormerBCDataset:
    """Deduplicated in-memory dataset of world epochs and Full-Control decisions."""

    def __init__(
        self,
        epochs: List[WorldEpochRecord],
        decisions: List[DecisionRecord],
    ) -> None:
        self.epochs = epochs
        self.decisions = decisions

        # Pre-index decisions by subsystem for fast stratified O(1) sampling
        self.indices_by_sub: Dict[int, List[int]] = {s: [] for s in range(N_SUBSYSTEMS)}
        for idx, dec in enumerate(self.decisions):
            sub = int(dec.sub_id)
            if 0 <= sub < N_SUBSYSTEMS:
                self.indices_by_sub[sub].append(idx)
        self.present_subsystems: List[int] = [s for s in range(N_SUBSYSTEMS) if self.indices_by_sub[s]]

        # Pre-compute per-decision Wonder-scrubbing base weights
        self.base_weights = np.ones(len(self.decisions), dtype=np.float32)
        for idx, dec in enumerate(self.decisions):
            ep = self.epochs[dec.epoch_idx]
            if dec.sub_id == 1 and dec.is_wonder_choice:
                if ep.num_cities < 4 or ep.num_wonders_owned >= 2:
                    self.base_weights[idx] = 0.1

        # Mutable per-decision AWBC multipliers (updated between epochs when AWBC is active)
        self.awbc_weights = np.ones(len(self.decisions), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.decisions)

    def domain_counts(self) -> Dict[int, int]:
        return {s: len(self.indices_by_sub[s]) for s in self.present_subsystems}

    def split_by_game_id(
        self,
        val_frac: float = 0.05,
        seed: int = 42,
    ) -> Tuple["PureCivFormerBCDataset", "PureCivFormerBCDataset"]:
        """Split strictly by whole `game_id` (zero temporal leakage across turns)."""
        game_ids = sorted({ep.game_id for ep in self.epochs})
        if len(game_ids) <= 1:
            return self, self
        rng = random.Random(seed)
        shuffled = list(game_ids)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * float(val_frac))))
        val_games = set(shuffled[:n_val])

        def _subset(keep_val: bool) -> PureCivFormerBCDataset:
            old_to_new: Dict[int, int] = {}
            new_epochs: List[WorldEpochRecord] = []
            for old_i, ep in enumerate(self.epochs):
                in_val = ep.game_id in val_games
                if in_val == keep_val:
                    old_to_new[old_i] = len(new_epochs)
                    new_epochs.append(ep)
            new_decs: List[DecisionRecord] = []
            for dec in self.decisions:
                if dec.epoch_idx in old_to_new:
                    new_decs.append(
                        DecisionRecord(
                            epoch_idx=old_to_new[dec.epoch_idx],
                            sub_id=dec.sub_id,
                            chosen_idx=dec.chosen_idx,
                            cand_feat=dec.cand_feat,
                            cand_verb=dec.cand_verb,
                            cand_ptr=dec.cand_ptr,
                            cand_rel_qr=dec.cand_rel_qr,
                            act_feat=dec.act_feat,
                            act_qr=dec.act_qr,
                            is_wonder_choice=dec.is_wonder_choice,
                            return_lambda=dec.return_lambda,
                            has_return=dec.has_return,
                        )
                    )
            return PureCivFormerBCDataset(new_epochs, new_decs)

        return _subset(keep_val=False), _subset(keep_val=True)


# ============================================================================
# FCT1 Binary Trajectory Shard Reader & Writer
# ============================================================================

def _open_maybe_compressed_read(path: Union[str, os.PathLike[str]]) -> bytes:
    p = str(path)
    if p.endswith(".zst"):
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as exc:
            raise ImportError("Reading .zst FCT1 shards requires `zstandard` installed") from exc
        with open(p, "rb") as fp:
            dctx = zstd.ZstdDecompressor()
            return dctx.decompress(fp.read())
    if p.endswith(".gz"):
        with gzip.open(p, "rb") as fp:
            return fp.read()
    with open(p, "rb") as fp:
        return fp.read()


def write_fct1_shard(
    path: Union[str, os.PathLike[str]],
    epochs: Sequence[WorldEpochRecord],
    decisions: Sequence[DecisionRecord],
    flags: int = 0,
) -> int:
    """Write a deduplicated `FCT1` binary trajectory shard. Returns bytes written."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack(
        FCT1_HEADER_FMT,
        FCT1_MAGIC,
        FCT1_VERSION,
        len(epochs),
        len(decisions),
        L_WORLD,
        D_WORLD_IN,
        D_CAND_IN,
        int(flags),
    )

    for ep in epochs:
        buf += struct.pack(
            FCT1_EPOCH_META_FMT,
            int(ep.epoch_id),
            int(ep.game_id),
            int(ep.turn),
            float(ep.target_v_win),
            float(ep.target_v_shape),
            int(ep.target_rank),
            int(ep.target_win_type),
            float(ep.target_clock),
            float(ep.target_vts_t25),
            float(ep.target_vts_t50),
            int(ep.target_plan),
            int(ep.num_cities),
            int(ep.num_wonders_owned),
        )
        buf += np.asarray(ep.world_feat, dtype="<f2").reshape(L_WORLD, D_WORLD_IN).tobytes()
        buf += np.asarray(ep.world_type, dtype=np.uint8).reshape(L_WORLD).tobytes()
        buf += np.asarray(ep.world_mask, dtype=np.uint8).reshape(L_WORLD).tobytes()
        buf += np.asarray(ep.world_hex_qr, dtype="<i2").reshape(L_WORLD, 2).tobytes()
        buf += np.asarray(ep.world_rel, dtype=np.uint8).reshape(L_WORLD, L_WORLD).tobytes()
        if ep.target_ent_aux is None:
            ent_aux = np.full((L_WORLD, N_ENTITY_AUX_TARGETS), -1, dtype=np.int8)
        else:
            ent_aux = np.asarray(ep.target_ent_aux, dtype=np.int8).reshape(L_WORLD, N_ENTITY_AUX_TARGETS)
        buf += ent_aux.tobytes()

    for dec in decisions:
        k = int(dec.cand_feat.shape[0])
        wonder_flag = (1 if dec.is_wonder_choice else 0) | (2 if dec.has_return else 0)
        buf += struct.pack(
            FCT1_DEC_META_FMT,
            int(dec.epoch_idx),
            int(dec.sub_id),
            int(dec.chosen_idx),
            k,
            wonder_flag,
            float(dec.return_lambda),
        )
        buf += np.asarray(dec.act_feat, dtype="<f2").reshape(D_ACT_IN).tobytes()
        buf += np.asarray(dec.act_qr, dtype="<i2").reshape(2).tobytes()
        buf += np.asarray(dec.cand_feat, dtype="<f2").reshape(k, D_CAND_IN).tobytes()
        buf += np.asarray(dec.cand_verb, dtype=np.uint8).reshape(k).tobytes()
        buf += np.asarray(dec.cand_ptr, dtype=np.int8).reshape(k).tobytes()
        buf += np.asarray(dec.cand_rel_qr, dtype="<i2").reshape(k, 2).tobytes()

    raw = bytes(buf)
    if str(out_path).endswith(".zst"):
        import zstandard as zstd  # type: ignore

        raw = zstd.ZstdCompressor(level=3).compress(raw)
    elif str(out_path).endswith(".gz"):
        raw = gzip.compress(raw)

    with open(out_path, "wb") as fp:
        fp.write(raw)
    return len(raw)


def read_fct1_shard(path: Union[str, os.PathLike[str]]) -> Tuple[List[WorldEpochRecord], List[DecisionRecord]]:
    """Read a deduplicated `FCT1` binary trajectory shard."""
    raw = _open_maybe_compressed_read(path)
    if len(raw) < FCT1_HEADER_BYTES:
        raise ValueError(f"Truncated FCT1 header in {path}")

    magic, version, n_epochs, n_decisions, l_world, d_world, d_cand, _flags = struct.unpack_from(
        FCT1_HEADER_FMT, raw, 0
    )
    if magic != FCT1_MAGIC:
        raise ValueError(f"Invalid FCT1 magic {magic!r} in {path}")
    if version != FCT1_VERSION:
        raise ValueError(f"Unsupported FCT1 version {version} in {path}")
    if l_world != L_WORLD or d_world != D_WORLD_IN or d_cand != D_CAND_IN:
        raise ValueError(f"FCT1 dims ({l_world}, {d_world}, {d_cand}) != expected ({L_WORLD}, {D_WORLD_IN}, {D_CAND_IN})")

    pos = FCT1_HEADER_BYTES
    ep_meta_size = struct.calcsize(FCT1_EPOCH_META_FMT)
    dec_meta_size = struct.calcsize(FCT1_DEC_META_FMT)

    wf_bytes = L_WORLD * D_WORLD_IN * 2
    wt_bytes = L_WORLD
    wm_bytes = L_WORLD
    wqr_bytes = L_WORLD * 2 * 2
    wrel_bytes = L_WORLD * L_WORLD
    waux_bytes = L_WORLD * N_ENTITY_AUX_TARGETS

    epochs: List[WorldEpochRecord] = []
    for _ in range(n_epochs):
        (
            epoch_id,
            game_id,
            turn,
            v_win,
            v_shape,
            rank,
            win_type,
            clock,
            vts25,
            vts50,
            plan,
            num_cities,
            num_wonders,
        ) = struct.unpack_from(FCT1_EPOCH_META_FMT, raw, pos)
        pos += ep_meta_size

        world_feat = np.frombuffer(raw, dtype="<f2", count=L_WORLD * D_WORLD_IN, offset=pos).astype(np.float32).reshape(L_WORLD, D_WORLD_IN)
        pos += wf_bytes
        world_type = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos).astype(np.int64).copy()
        pos += wt_bytes
        world_mask = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos).astype(bool).copy()
        pos += wm_bytes
        world_hex_qr = np.frombuffer(raw, dtype="<i2", count=L_WORLD * 2, offset=pos).astype(np.int32).reshape(L_WORLD, 2).copy()
        pos += wqr_bytes
        world_rel = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD * L_WORLD, offset=pos).reshape(L_WORLD, L_WORLD).copy()
        pos += wrel_bytes
        target_ent_aux = np.frombuffer(raw, dtype=np.int8, count=L_WORLD * N_ENTITY_AUX_TARGETS, offset=pos).reshape(L_WORLD, N_ENTITY_AUX_TARGETS).copy()
        pos += waux_bytes

        epochs.append(
            WorldEpochRecord(
                epoch_id=int(epoch_id),
                game_id=int(game_id),
                turn=int(turn),
                world_feat=world_feat,
                world_type=world_type,
                world_mask=world_mask,
                world_hex_qr=world_hex_qr,
                world_rel=world_rel,
                target_v_win=float(v_win),
                target_v_shape=float(v_shape),
                target_rank=int(rank),
                target_win_type=int(win_type),
                target_clock=float(clock),
                target_vts_t25=float(vts25),
                target_vts_t50=float(vts50),
                target_plan=int(plan),
                num_cities=int(num_cities),
                num_wonders_owned=int(num_wonders),
                target_ent_aux=target_ent_aux,
            )
        )

    decisions: List[DecisionRecord] = []
    for _ in range(n_decisions):
        epoch_idx, sub_id, chosen_idx, k_cands, wonder_flag, ret_lam = struct.unpack_from(
            FCT1_DEC_META_FMT, raw, pos
        )
        pos += dec_meta_size

        act_feat = np.frombuffer(raw, dtype="<f2", count=D_ACT_IN, offset=pos).astype(np.float32).copy()
        pos += D_ACT_IN * 2
        act_qr = np.frombuffer(raw, dtype="<i2", count=2, offset=pos).astype(np.int32).copy()
        pos += 4

        cand_feat = np.frombuffer(raw, dtype="<f2", count=k_cands * D_CAND_IN, offset=pos).astype(np.float32).reshape(k_cands, D_CAND_IN).copy()
        pos += k_cands * D_CAND_IN * 2
        cand_verb = np.frombuffer(raw, dtype=np.uint8, count=k_cands, offset=pos).astype(np.int64).copy()
        pos += k_cands
        cand_ptr = np.frombuffer(raw, dtype=np.int8, count=k_cands, offset=pos).astype(np.int64).copy()
        pos += k_cands
        cand_rel_qr = np.frombuffer(raw, dtype="<i2", count=k_cands * 2, offset=pos).astype(np.int32).reshape(k_cands, 2).copy()
        pos += k_cands * 4

        decisions.append(
            DecisionRecord(
                epoch_idx=int(epoch_idx),
                sub_id=int(sub_id),
                chosen_idx=int(chosen_idx),
                cand_feat=cand_feat,
                cand_verb=cand_verb,
                cand_ptr=cand_ptr,
                cand_rel_qr=cand_rel_qr,
                act_feat=act_feat,
                act_qr=act_qr,
                is_wonder_choice=bool(wonder_flag & 1),
                return_lambda=float(ret_lam),
                has_return=bool(wonder_flag & 2),
            )
        )

    return epochs, decisions


# ============================================================================
# JSONL BC Record Reader (Compatible with CIV5_FC_RECORD_BC_PATH)
# ============================================================================

def _default_world_types() -> np.ndarray:
    wt = np.zeros(L_WORLD, dtype=np.int64)
    for tid, start, end in WORLD_TYPE_RANGES:
        wt[start:end] = tid
    return wt


def _parse_sub_id(rec: Dict[str, Any]) -> int:
    if "sub_id" in rec and rec["sub_id"] is not None:
        return int(rec["sub_id"])
    name = str(rec.get("subsystem", "SUB_RESEARCH")).strip().upper()
    if name in SUBSYSTEM_NAME_TO_ID:
        return SUBSYSTEM_NAME_TO_ID[name]
    prefixed = f"SUB_{name}"
    if prefixed in SUBSYSTEM_NAME_TO_ID:
        return SUBSYSTEM_NAME_TO_ID[prefixed]
    return 0


def _infer_is_wonder(sub_id: int, chosen_cand: Dict[str, Any], rec: Dict[str, Any]) -> bool:
    if "is_wonder_choice" in rec:
        return bool(rec["is_wonder_choice"])
    if sub_id != 1:
        return False
    tag = str(chosen_cand.get("tag", "")).upper()
    return "WONDER" in tag or "BUILDING_GREAT_" in tag or "BUILDING_PYRAMID" in tag or "BUILDING_STONEHENGE" in tag


def read_jsonl_bc_records(
    path: Union[str, os.PathLike[str]],
    default_game_id: int = 0,
) -> Tuple[List[WorldEpochRecord], List[DecisionRecord]]:
    """Read `CIV5_FC_RECORD_BC_PATH` JSONL records (minimal or world-enriched)."""
    p = str(path)
    opener = gzip.open if p.endswith(".gz") else open
    epochs: List[WorldEpochRecord] = []
    decisions: List[DecisionRecord] = []
    epoch_key_to_idx: Dict[Tuple[int, int], int] = {}

    default_wt = _default_world_types()

    with opener(p, "rt", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cands = rec.get("candidates") or []
            chosen_idx = int(rec.get("chosen_idx", -1))
            if not cands or chosen_idx < 0 or chosen_idx >= len(cands):
                continue

            sub_id = _parse_sub_id(rec)
            game_id = int(rec.get("game_id", default_game_id))
            turn = int(rec.get("turn", 0))
            epoch_id = int(rec.get("world_epoch_id", line_no))
            epoch_key = (game_id, epoch_id)

            if epoch_key not in epoch_key_to_idx:
                if "world_feat" in rec:
                    wf = np.asarray(rec["world_feat"], dtype=np.float32)
                    if wf.shape != (L_WORLD, D_WORLD_IN):
                        padded = np.zeros((L_WORLD, D_WORLD_IN), dtype=np.float32)
                        r_n = min(L_WORLD, wf.shape[0])
                        c_n = min(D_WORLD_IN, wf.shape[1])
                        padded[:r_n, :c_n] = wf[:r_n, :c_n]
                        wf = padded
                    wt = np.asarray(rec.get("world_type", default_wt), dtype=np.int64)[:L_WORLD]
                    wm = np.asarray(rec.get("world_mask", np.ones(L_WORLD, dtype=bool)), dtype=bool)[:L_WORLD]
                    wqr = np.asarray(
                        rec.get("world_hex_qr", np.full((L_WORLD, 2), -1, dtype=np.int32)),
                        dtype=np.int32,
                    )[:L_WORLD]
                    wrel = np.asarray(
                        rec.get("world_rel", np.full((L_WORLD, L_WORLD), 3, dtype=np.uint8)),
                        dtype=np.uint8,
                    )[:L_WORLD, :L_WORLD]
                else:
                    # Synthesize canonical L=64 world state from CivFullControlCore.h `state_summary`
                    wf = np.zeros((L_WORLD, D_WORLD_IN), dtype=np.float32)
                    summary = rec.get("state_summary") or []
                    n_s = min(len(summary), D_WORLD_IN)
                    if n_s > 0:
                        wf[WORLD_SLOT_EMP, :n_s] = np.asarray(summary[:n_s], dtype=np.float32)
                    wt = default_wt.copy()
                    wm = np.zeros(L_WORLD, dtype=bool)
                    wm[WORLD_SLOT_EMP] = True
                    wm[WORLD_SLOT_MEM] = True
                    wm[WORLD_SLOT_PLAN] = True
                    wqr = np.full((L_WORLD, 2), -1, dtype=np.int32)
                    wrel = np.full((L_WORLD, L_WORLD), 3, dtype=np.uint8)
                    wrel[:3, :3] = 0

                # Estimate num_cities from empire_feat[2] = log1p(numCities)/3.0 if not provided
                if "num_cities" in rec:
                    num_cities = int(rec["num_cities"])
                else:
                    c_log = float(wf[WORLD_SLOT_EMP, 2])
                    num_cities = max(1, int(round(math.expm1(max(0.0, c_log * 3.0)))))

                ent_aux = None
                if "target_ent_aux" in rec and rec["target_ent_aux"] is not None:
                    ent_aux = np.asarray(rec["target_ent_aux"], dtype=np.int8).reshape(L_WORLD, N_ENTITY_AUX_TARGETS)

                ep = WorldEpochRecord(
                    epoch_id=epoch_id,
                    game_id=game_id,
                    turn=turn,
                    world_feat=wf,
                    world_type=wt,
                    world_mask=wm,
                    world_hex_qr=wqr,
                    world_rel=wrel,
                    target_v_win=float(rec.get("target_v_win", 0.0)),
                    target_v_shape=float(rec.get("target_v_shape", 0.0)),
                    target_rank=int(rec.get("target_rank", -1)),
                    target_win_type=int(rec.get("target_win_type", -1)),
                    target_clock=float(rec.get("target_clock", -1.0)),
                    target_vts_t25=float(rec.get("target_vts_t25", -1.0)),
                    target_vts_t50=float(rec.get("target_vts_t50", -1.0)),
                    target_plan=int(rec.get("target_plan", -1)),
                    num_cities=num_cities,
                    num_wonders_owned=int(rec.get("num_wonders_owned", 0)),
                    target_ent_aux=ent_aux,
                )
                epoch_key_to_idx[epoch_key] = len(epochs)
                epochs.append(ep)

            ep_idx = epoch_key_to_idx[epoch_key]
            k = len(cands)
            cand_feat = np.zeros((k, D_CAND_IN), dtype=np.float32)
            cand_verb = np.zeros(k, dtype=np.int64)
            cand_ptr = np.full(k, -1, dtype=np.int64)
            cand_rel_qr = np.full((k, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int32)

            if "act_qr" in rec:
                act_qr = np.asarray(rec["act_qr"], dtype=np.int32).reshape(2)
            else:
                act_qr = np.array([-1, -1], dtype=np.int32)

            if "act_feat" in rec:
                af = np.asarray(rec["act_feat"], dtype=np.float32).reshape(-1)
                act_feat = np.zeros(D_ACT_IN, dtype=np.float32)
                act_feat[: min(len(af), D_ACT_IN)] = af[: min(len(af), D_ACT_IN)]
            else:
                act_feat = np.zeros(D_ACT_IN, dtype=np.float32)
                act_feat[0] = float(turn) / 300.0

            for ci, c in enumerate(cands):
                cf = c.get("feat") or []
                n_cf = min(len(cf), D_CAND_IN)
                if n_cf > 0:
                    cand_feat[ci, :n_cf] = np.asarray(cf[:n_cf], dtype=np.float32)
                verb_raw = c.get("verb", c.get("sub_id", 0))
                cand_verb[ci] = max(0, int(verb_raw)) % N_VERBS
                cand_ptr[ci] = int(c.get("ptr", -1))

                if "rel_qr" in c:
                    cand_rel_qr[ci] = np.asarray(c["rel_qr"], dtype=np.int32).reshape(2)
                else:
                    cx = int(c.get("x", -1))
                    cy = int(c.get("y", -1))
                    if cx >= 0 and cy >= 0 and act_qr[1] >= 0:
                        c_qr = offset_xy_to_axial_qr(torch.tensor(cx), torch.tensor(cy)).numpy()
                        cand_rel_qr[ci] = (c_qr - act_qr).astype(np.int32)

            decisions.append(
                DecisionRecord(
                    epoch_idx=ep_idx,
                    sub_id=sub_id,
                    chosen_idx=chosen_idx,
                    cand_feat=cand_feat,
                    cand_verb=cand_verb,
                    cand_ptr=cand_ptr,
                    cand_rel_qr=cand_rel_qr,
                    act_feat=act_feat,
                    act_qr=act_qr,
                    is_wonder_choice=_infer_is_wonder(sub_id, cands[chosen_idx], rec),
                    return_lambda=float(rec.get("return_lambda", 0.0)),
                    has_return=("return_lambda" in rec),
                )
            )

    return epochs, decisions


def load_bc_dataset(paths: Sequence[Union[str, os.PathLike[str]]]) -> PureCivFormerBCDataset:
    """Load one or more `FCT1` shards and/or JSONL BC files into a single dataset."""
    all_epochs: List[WorldEpochRecord] = []
    all_decisions: List[DecisionRecord] = []
    for file_idx, p in enumerate(paths):
        p_str = str(p)
        is_fct1 = p_str.endswith(".fct1") or p_str.endswith(".fct1.zst") or p_str.endswith(".fct1.gz")
        if not is_fct1:
            # Sniff magic bytes for extension-agnostic loading
            try:
                with open(p_str, "rb") as fp:
                    head = fp.read(4)
                is_fct1 = head == FCT1_MAGIC
            except OSError:
                is_fct1 = False
        if is_fct1:
            eps, decs = read_fct1_shard(p_str)
        else:
            eps, decs = read_jsonl_bc_records(p_str, default_game_id=file_idx)
        offset = len(all_epochs)
        all_epochs.extend(eps)
        for d in decs:
            d.epoch_idx += offset
            all_decisions.append(d)
    return PureCivFormerBCDataset(all_epochs, all_decisions)


# ============================================================================
# Stratified Domain-Balanced Sampler + Batch Collation & Entity Permutation
# ============================================================================

class DomainBalancedBatchSampler:
    """Square-root domain-balanced sampler (`p_d ∝ N_d^alpha`, with per-domain floor)."""

    def __init__(
        self,
        dataset: PureCivFormerBCDataset,
        batch_size: int = 256,
        alpha: float = 0.45,
        min_per_domain: int = 64,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.alpha = float(alpha)
        self.present = list(dataset.present_subsystems)
        if not self.present:
            raise ValueError("Dataset contains zero valid decisions")

        n_dom = len(self.present)
        # Auto-cap floor cleanly when batch_size < 4096 (e.g. unit tests / small smoke batches)
        max_feasible_floor = max(1, self.batch_size // max(2 * n_dom, 1))
        self.min_per_domain = min(int(min_per_domain), max_feasible_floor)

        # Compute target integer quota per domain in each batch
        counts = np.array([len(dataset.indices_by_sub[s]) for s in self.present], dtype=np.float64)
        weights = np.power(counts, self.alpha)
        probs = weights / weights.sum()

        quotas = np.full(n_dom, self.min_per_domain, dtype=np.int64)
        rem = self.batch_size - int(quotas.sum())
        if rem > 0:
            extra_float = probs * rem
            extra_int = np.floor(extra_float).astype(np.int64)
            quotas += extra_int
            leftover = self.batch_size - int(quotas.sum())
            if leftover > 0:
                order = np.argsort(-(extra_float - extra_int))
                quotas[order[:leftover]] += 1
        elif rem < 0:
            # Extremely tiny batch_size < n_dom: sample according to probs
            quotas = np.zeros(n_dom, dtype=np.int64)
            picks = np.argsort(-probs)[: self.batch_size]
            quotas[picks] = 1

        self.domain_quotas: Dict[int, int] = {s: int(q) for s, q in zip(self.present, quotas)}
        self.steps_per_epoch = (
            int(steps_per_epoch)
            if steps_per_epoch is not None
            else max(1, int(math.ceil(len(dataset) / float(self.batch_size))))
        )
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterable[List[int]]:
        for _ in range(self.steps_per_epoch):
            batch_indices: List[int] = []
            for sub, q in self.domain_quotas.items():
                if q <= 0:
                    continue
                pool = self.dataset.indices_by_sub[sub]
                n_pool = len(pool)
                replace = q > n_pool
                picked = self.rng.choice(n_pool, size=q, replace=replace)
                batch_indices.extend(pool[int(i)] for i in picked)
            self.rng.shuffle(batch_indices)
            yield batch_indices


def collate_bc_batch(
    dataset: PureCivFormerBCDataset,
    indices: Sequence[int],
    device: Union[str, torch.device] = "cpu",
    *,
    permute_entities: bool = False,
    world_token_dropout: float = 0.0,
    mask_recon_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Collate decision indices into padded GPU/CPU tensors with optional anti-collapse augs."""
    B = len(indices)
    if rng is None:
        rng = np.random.default_rng()

    max_k = max(int(dataset.decisions[i].cand_feat.shape[0]) for i in indices)

    world_feat = np.zeros((B, L_WORLD, D_WORLD_IN), dtype=np.float32)
    world_type = np.zeros((B, L_WORLD), dtype=np.int64)
    world_mask = np.zeros((B, L_WORLD), dtype=bool)
    world_hex_qr = np.full((B, L_WORLD, 2), -1, dtype=np.int64)
    world_rel = np.full((B, L_WORLD, L_WORLD), 3, dtype=np.int64)

    act_feat = np.zeros((B, D_ACT_IN), dtype=np.float32)
    act_qr = np.full((B, 2), -1, dtype=np.int64)
    sub_id = np.zeros(B, dtype=np.int64)
    chosen_idx = np.zeros(B, dtype=np.int64)

    cand_feat = np.zeros((B, max_k, D_CAND_IN), dtype=np.float32)
    cand_verb = np.zeros((B, max_k), dtype=np.int64)
    cand_ptr = np.full((B, max_k), -1, dtype=np.int64)
    cand_rel_qr = np.full((B, max_k, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int64)
    cand_mask = np.zeros((B, max_k), dtype=bool)

    sample_weight = np.ones(B, dtype=np.float32)
    target_v_win = np.zeros(B, dtype=np.float32)
    target_v_shape = np.zeros(B, dtype=np.float32)
    target_rank = np.full(B, -1, dtype=np.int64)
    target_win_type = np.full(B, -1, dtype=np.int64)
    target_clock = np.full(B, -1.0, dtype=np.float32)
    target_vts_future = np.full((B, 2), -1.0, dtype=np.float32)
    target_plan = np.full(B, -1, dtype=np.int64)
    target_ent_aux = np.full((B, L_WORLD, N_ENTITY_AUX_TARGETS), -1, dtype=np.int8)
    masked_token_bool = np.zeros((B, L_WORLD), dtype=bool)

    for b, dec_i in enumerate(indices):
        dec = dataset.decisions[dec_i]
        ep = dataset.epochs[dec.epoch_idx]

        wf = ep.world_feat
        wt = ep.world_type
        wm = ep.world_mask
        wqr = ep.world_hex_qr
        wrel = ep.world_rel
        e_aux = ep.target_ent_aux
        c_ptr = dec.cand_ptr.copy()

        if permute_entities:
            perm = np.arange(L_WORLD, dtype=np.int64)
            inv_perm = np.arange(L_WORLD, dtype=np.int64)
            for start, end in PERMUTABLE_SLOT_RANGES:
                sub_p = rng.permutation(np.arange(start, end, dtype=np.int64))
                perm[start:end] = sub_p
                inv_perm[sub_p] = np.arange(start, end, dtype=np.int64)
            wf = wf[perm]
            wt = wt[perm]
            wm = wm[perm]
            wqr = wqr[perm]
            wrel = wrel[perm][:, perm]
            if e_aux is not None:
                e_aux = e_aux[perm]
            valid_p = (c_ptr >= 0) & (c_ptr < L_WORLD)
            c_ptr[valid_p] = inv_perm[c_ptr[valid_p]]

        # Optional world-token dropout (never drops [EMP]/[MEM]/[PLAN] slots 0..2)
        wm_eff = wm.copy()
        if world_token_dropout > 0.0:
            drop = rng.random(L_WORLD) < world_token_dropout
            drop[:3] = False
            wm_eff[drop] = False

        # Optional 15% masked-entity reconstruction mask (non-special alive slots only)
        if mask_recon_prob > 0.0:
            m_rec = (rng.random(L_WORLD) < mask_recon_prob) & wm_eff
            m_rec[:3] = False
            masked_token_bool[b] = m_rec

        world_feat[b] = wf
        world_type[b] = wt
        world_mask[b] = wm_eff
        world_hex_qr[b] = wqr
        world_rel[b] = wrel

        act_feat[b] = dec.act_feat
        act_qr[b] = dec.act_qr
        sub_id[b] = dec.sub_id
        chosen_idx[b] = dec.chosen_idx

        k = dec.cand_feat.shape[0]
        cand_feat[b, :k] = dec.cand_feat
        cand_verb[b, :k] = dec.cand_verb
        cand_ptr[b, :k] = c_ptr
        cand_rel_qr[b, :k] = dec.cand_rel_qr
        cand_mask[b, :k] = True

        sample_weight[b] = float(dataset.base_weights[dec_i] * dataset.awbc_weights[dec_i])
        target_v_win[b] = ep.target_v_win
        target_v_shape[b] = ep.target_v_shape
        target_rank[b] = ep.target_rank
        target_win_type[b] = ep.target_win_type
        target_clock[b] = ep.target_clock
        target_vts_future[b, 0] = ep.target_vts_t25
        target_vts_future[b, 1] = ep.target_vts_t50
        target_plan[b] = ep.target_plan
        if e_aux is not None:
            target_ent_aux[b] = e_aux

    dev = torch.device(device)
    return {
        "world_feat": torch.from_numpy(world_feat).to(dev),
        "world_type": torch.from_numpy(world_type).to(dev),
        "world_mask": torch.from_numpy(world_mask).to(dev),
        "world_hex_qr": torch.from_numpy(world_hex_qr).to(dev),
        "world_rel": torch.from_numpy(world_rel).to(dev),
        "act_feat": torch.from_numpy(act_feat).to(dev),
        "act_qr": torch.from_numpy(act_qr).to(dev),
        "sub_id": torch.from_numpy(sub_id).to(dev),
        "chosen_idx": torch.from_numpy(chosen_idx).to(dev),
        "cand_feat": torch.from_numpy(cand_feat).to(dev),
        "cand_verb": torch.from_numpy(cand_verb).to(dev),
        "cand_ptr": torch.from_numpy(cand_ptr).to(dev),
        "cand_rel_qr": torch.from_numpy(cand_rel_qr).to(dev),
        "cand_mask": torch.from_numpy(cand_mask).to(dev),
        "sample_weight": torch.from_numpy(sample_weight).to(dev),
        "target_v_win": torch.from_numpy(target_v_win).to(dev),
        "target_v_shape": torch.from_numpy(target_v_shape).to(dev),
        "target_rank": torch.from_numpy(target_rank).to(dev),
        "target_win_type": torch.from_numpy(target_win_type).to(dev),
        "target_clock": torch.from_numpy(target_clock).to(dev),
        "target_vts_future": torch.from_numpy(target_vts_future).to(dev),
        "target_plan": torch.from_numpy(target_plan).to(dev),
        "target_ent_aux": torch.from_numpy(target_ent_aux).to(dev),
        "masked_token_bool": torch.from_numpy(masked_token_bool).to(dev),
    }


# ============================================================================
# Clipped AWBC Weighting (Macro Domains Only, Auto-Beta for ESS >= 50%)
# ============================================================================

def compute_clipped_awbc_weights(
    advantages: np.ndarray,
    is_macro: np.ndarray,
    *,
    w_min: float = 0.25,
    w_max: float = 3.0,
    target_ess: float = 0.50,
) -> Tuple[np.ndarray, float, float]:
    """Compute clipped Advantage-Weighted BC weights `clip(exp(A/beta), 0.25, 3.0)` on macro domains.

    Auto-tunes `beta` via binary search so Effective Sample Size `ESS >= target_ess`.
    Micro domains always keep weight `1.0`.

    Returns:
        `(weights, chosen_beta, achieved_ess)`
    """
    adv = np.asarray(advantages, dtype=np.float64)
    macro = np.asarray(is_macro, dtype=bool)
    weights = np.ones_like(adv, dtype=np.float32)

    if not np.any(macro):
        return weights, 1.0, 1.0

    a_m = adv[macro]
    a_m = a_m - np.mean(a_m)
    a_std = float(np.std(a_m))
    if a_std < 1e-6:
        return weights, 1.0, 1.0

    def _eval(beta: float) -> Tuple[np.ndarray, float]:
        scaled = np.clip(a_m / max(beta, 1e-6), -20.0, 20.0)
        w = np.clip(np.exp(scaled), w_min, w_max)
        ess = float((np.sum(w) ** 2) / (len(w) * np.sum(w * w) + 1e-12))
        return w, ess

    # Binary search smallest beta >= 0.05 * a_std that achieves ESS >= target_ess
    lo = 0.05 * a_std
    hi = 10.0 * a_std
    w_hi, ess_hi = _eval(hi)
    if ess_hi < target_ess:
        weights[macro] = w_hi.astype(np.float32)
        return weights, hi, ess_hi

    best_beta = hi
    best_w = w_hi
    best_ess = ess_hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        w_m, ess_m = _eval(mid)
        if ess_m >= target_ess:
            best_beta, best_w, best_ess = mid, w_m, ess_m
            hi = mid
        else:
            lo = mid

    weights[macro] = best_w.astype(np.float32)
    return weights, float(best_beta), float(best_ess)


# ============================================================================
# BC Losses (Domain-Smoothed Policy CE + Value/Aux + Masked-Entity Recon)
# ============================================================================

def masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    eps_per_sample: torch.Tensor,
) -> torch.Tensor:
    """Per-sample label-smoothed cross-entropy strictly over legal candidates `[B]`."""
    B, K = logits.shape
    legal = cand_mask.to(dtype=torch.bool)
    neg_val = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
    safe_logits = logits.float().masked_fill(~legal, neg_val)
    log_probs = F.log_softmax(safe_logits, dim=-1)  # [B, K]

    n_legal = legal.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    eps = eps_per_sample.float().view(B, 1)
    # Zero smoothing when K_legal == 1
    eps = torch.where(n_legal > 1.0, eps, torch.zeros_like(eps))

    one_hot = F.one_hot(targets.clamp(0, K - 1), num_classes=K).float()
    uniform_legal = legal.float() / n_legal
    smooth_target = (1.0 - eps) * one_hot + eps * uniform_legal
    smooth_target = smooth_target * legal.float()
    smooth_target = smooth_target / smooth_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # Zero out illegal entries before multiplying with log_probs to avoid 0 * (-inf)
    safe_lp = torch.where(legal, log_probs, torch.zeros_like(log_probs))
    return -(smooth_target * safe_lp).sum(dim=-1)


def compute_bc_losses(
    model: _CivFormerBase,
    batch: Dict[str, torch.Tensor],
    *,
    cand_feat_dropout: float = 0.0,
    aux_weight: float = 0.25,
    mask_recon_weight: float = 0.10,
    map_w: int = 0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run full forward pass and compute policy + critic + aux + masked-entity recon losses."""
    device = batch["world_feat"].device
    masked_tok = batch["masked_token_bool"]
    use_mask = bool(masked_tok.any().item())

    H_world, mem_next, _plan_probs = model.encode_world(
        world_feat=batch["world_feat"],
        world_type=batch["world_type"],
        world_mask=batch["world_mask"],
        world_hex_qr=batch["world_hex_qr"],
        world_rel=batch["world_rel"],
        mem_prev=None,
        map_w=map_w,
        masked_token_bool=(masked_tok if use_mask else None),
    )

    logits = model.score_actions(
        H_world=H_world,
        world_mask=batch["world_mask"],
        world_hex_qr=batch["world_hex_qr"],
        act_feat=batch["act_feat"],
        act_qr=batch["act_qr"],
        sub_id=batch["sub_id"],
        cand_feat=batch["cand_feat"],
        cand_verb=batch["cand_verb"],
        cand_ptr=batch["cand_ptr"],
        cand_rel_qr=batch["cand_rel_qr"],
        cand_mask=batch["cand_mask"],
        map_w=map_w,
        cand_feat_dropout=cand_feat_dropout,
    )

    # 1. Domain-smoothed, domain-weighted, Wonder-scrubbed & AWBC-weighted Policy Loss
    sub_id = batch["sub_id"]
    eps_tbl = torch.tensor(DOMAIN_LABEL_SMOOTHING, device=device, dtype=torch.float32)
    dom_w_tbl = torch.tensor(DOMAIN_LOSS_WEIGHTS, device=device, dtype=torch.float32)
    eps_vec = eps_tbl[sub_id]
    dom_w_vec = dom_w_tbl[sub_id]
    # Normalize domain weights within batch so mean equals 1.0
    dom_w_vec = dom_w_vec / dom_w_vec.mean().clamp(min=1e-6)

    ce_per_item = masked_label_smoothed_ce(logits, batch["chosen_idx"], batch["cand_mask"], eps_vec)
    total_w = dom_w_vec * batch["sample_weight"].float()
    loss_policy = (ce_per_item * total_w).sum() / total_w.sum().clamp(min=1e-6)

    # 2. Training-Only Critic & Aux Heads (backprop ENABLED into World Encoder from Step 1!)
    aux_out = model.compute_critic_and_aux(H_world, batch["world_mask"], mem_next, grad_scale_factor=1.0)
    th = model.training_heads

    # (a) Dual HL-Gauss Value + 6-way Rank (relative weight 0.15 / 0.25 = 0.60 of aux_weight)
    l_v_win = hl_gauss_loss(aux_out["v_win_logits"], batch["target_v_win"], th.win_supports, th.win_sigma)
    l_v_shape = hl_gauss_loss(aux_out["v_shape_logits"], batch["target_v_shape"], th.shape_supports, th.shape_sigma)
    loss_val = 0.5 * (l_v_win + l_v_shape)

    rank_valid = (batch["target_rank"] >= 0) & (batch["target_rank"] < N_FINAL_RANKS)
    if bool(rank_valid.any().item()):
        loss_val = loss_val + 0.25 * F.cross_entropy(
            aux_out["rank_logits"][rank_valid].float(), batch["target_rank"][rank_valid]
        )

    # (b) Victory-Clock / 5-way Win-Type / T+25 & T+50 VTS / [PLAN] Posture (0.05 / 0.25 = 0.20 of aux_weight)
    loss_clock_vts = torch.zeros((), device=device, dtype=torch.float32)
    clock_valid = batch["target_clock"] >= 0.0
    if bool(clock_valid.any().item()):
        loss_clock_vts = loss_clock_vts + F.smooth_l1_loss(
            aux_out["clock_pred"][clock_valid].float(), batch["target_clock"][clock_valid].float()
        )
    wt_valid = (batch["target_win_type"] >= 0) & (batch["target_win_type"] < N_WIN_TYPES)
    if bool(wt_valid.any().item()):
        loss_clock_vts = loss_clock_vts + F.cross_entropy(
            aux_out["win_type_logits"][wt_valid].float(), batch["target_win_type"][wt_valid]
        )
    vts_valid = batch["target_vts_future"] >= 0.0
    if bool(vts_valid.any().item()):
        loss_clock_vts = loss_clock_vts + F.smooth_l1_loss(
            aux_out["vts_future_pred"][vts_valid].float(), batch["target_vts_future"][vts_valid].float()
        )
    plan_valid = (batch["target_plan"] >= 0) & (batch["target_plan"] < N_PLANS)
    if bool(plan_valid.any().item()) and getattr(model, "_last_plan_logits", None) is not None:
        loss_clock_vts = loss_clock_vts + F.cross_entropy(
            model._last_plan_logits[plan_valid].float(), batch["target_plan"][plan_valid]  # type: ignore[index]
        )

    # (c) Per-Entity Survival/Threat Aux on H_world[i] (0.05 / 0.25 = 0.20 of aux_weight)
    ent_tgt = batch["target_ent_aux"]
    ent_valid = (ent_tgt >= 0) & batch["world_mask"].unsqueeze(-1)
    if bool(ent_valid.any().item()):
        loss_ent_aux = F.binary_cross_entropy_with_logits(
            aux_out["ent_aux_logits"][ent_valid].float(),
            ent_tgt[ent_valid].float(),
        )
    else:
        loss_ent_aux = torch.zeros((), device=device, dtype=torch.float32)

    # (d) BC-only Masked-Entity Feature Reconstruction on H_world[i] (weight 0.10)
    if use_mask:
        loss_mask_recon = F.mse_loss(
            aux_out["mask_recon_pred"][masked_tok].float(),
            batch["world_feat"][masked_tok].float(),
        )
    else:
        loss_mask_recon = torch.zeros((), device=device, dtype=torch.float32)

    # Compose total BC loss matching Section 3.2: L_policy + aux_weight*(0.6 L_val + 0.2 L_clock + 0.2 L_ent) + 0.10 L_recon
    loss_aux_combined = 0.60 * loss_val + 0.20 * loss_clock_vts + 0.20 * loss_ent_aux
    total_loss = loss_policy + float(aux_weight) * loss_aux_combined + float(mask_recon_weight) * loss_mask_recon

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        top1 = (preds == batch["chosen_idx"]).float().mean().item()

    metrics = {
        "loss_total": float(total_loss.detach().item()),
        "loss_policy": float(loss_policy.detach().item()),
        "loss_val": float(loss_val.detach().item()),
        "loss_clock_vts": float(loss_clock_vts.detach().item()),
        "loss_ent_aux": float(loss_ent_aux.detach().item()),
        "loss_mask_recon": float(loss_mask_recon.detach().item()),
        "top1": float(top1),
    }
    return total_loss, metrics


# ============================================================================
# Post-BC Per-Domain Temperature Calibration & ECE
# ============================================================================

def compute_ece(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over legal candidate softmax confidences."""
    with torch.no_grad():
        legal = cand_mask.to(dtype=torch.bool)
        safe = logits.float().masked_fill(~legal, -1e9)
        probs = F.softmax(safe, dim=-1)
        confs, preds = probs.max(dim=-1)
        correct = (preds == targets).float()

        ece = 0.0
        n = max(int(targets.numel()), 1)
        edges = torch.linspace(0.0, 1.0, steps=n_bins + 1, device=logits.device)
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
            cnt = int(in_bin.sum().item())
            if cnt > 0:
                acc = float(correct[in_bin].mean().item())
                conf = float(confs[in_bin].mean().item())
                ece += (cnt / float(n)) * abs(acc - conf)
        return float(ece)


def calibrate_domain_temperatures(
    model: _CivFormerBase,
    batches: Sequence[Dict[str, torch.Tensor]],
    *,
    apply_to_model: bool = True,
    map_w: int = 0,
    min_temp: float = 0.25,
    max_temp: float = 4.0,
    opt_steps: int = 80,
) -> Dict[str, Any]:
    """Fit scalar temperature `T_d` per subsystem on validation data to minimize NLL.

    Optionally folds `1.0 / T_d` directly into `model.domain_temp_scale`.
    """
    was_training = model.training
    model.eval()

    per_sub_logits: Dict[int, List[torch.Tensor]] = {s: [] for s in range(N_SUBSYSTEMS)}
    per_sub_targets: Dict[int, List[torch.Tensor]] = {s: [] for s in range(N_SUBSYSTEMS)}
    per_sub_masks: Dict[int, List[torch.Tensor]] = {s: [] for s in range(N_SUBSYSTEMS)}

    with torch.no_grad():
        for batch in batches:
            H_world, _mem, _plan = model.encode_world(
                batch["world_feat"],
                batch["world_type"],
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["world_rel"],
                None,
                map_w=map_w,
            )
            scaled_logits = model.score_actions(
                H_world,
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
                map_w=map_w,
            )
            # Recover unscaled logits so T_d is fitted cleanly from T=1.0
            cur_scale = model.domain_temp_scale[batch["sub_id"]].unsqueeze(-1).clamp(min=1e-4)
            raw_logits = scaled_logits.float() / cur_scale.float()
            raw_logits = raw_logits.masked_fill(~batch["cand_mask"].to(dtype=torch.bool), -1e9)

            subs = batch["sub_id"].cpu().tolist()
            for b, s in enumerate(subs):
                per_sub_logits[s].append(raw_logits[b : b + 1].cpu())
                per_sub_targets[s].append(batch["chosen_idx"][b : b + 1].cpu())
                per_sub_masks[s].append(batch["cand_mask"][b : b + 1].cpu())

    temperatures: Dict[int, float] = {}
    nll_before: Dict[int, float] = {}
    nll_after: Dict[int, float] = {}
    ece_before: Dict[int, float] = {}
    ece_after: Dict[int, float] = {}

    log_min = math.log(min_temp)
    log_max = math.log(max_temp)

    for s in range(N_SUBSYSTEMS):
        if not per_sub_logits[s]:
            temperatures[s] = 1.0
            continue
        max_k = max(t.shape[1] for t in per_sub_logits[s])
        lg_list = []
        mk_list = []
        for lg, mk in zip(per_sub_logits[s], per_sub_masks[s]):
            if lg.shape[1] < max_k:
                pad = max_k - lg.shape[1]
                lg = F.pad(lg, (0, pad), value=-1e9)
                mk = F.pad(mk, (0, pad), value=False)
            lg_list.append(lg)
            mk_list.append(mk)
        L_cat = torch.cat(lg_list, dim=0)
        T_cat = torch.cat(per_sub_targets[s], dim=0)
        M_cat = torch.cat(mk_list, dim=0).to(dtype=torch.bool)

        with torch.no_grad():
            nll_before[s] = float(F.cross_entropy(L_cat.masked_fill(~M_cat, -1e9), T_cat).item())
            ece_before[s] = compute_ece(L_cat, T_cat, M_cat)

        log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt = torch.optim.Adam([log_t], lr=0.05)
        for _ in range(opt_steps):
            opt.zero_grad()
            temp = torch.exp(log_t.clamp(log_min, log_max))
            scaled = (L_cat / temp).masked_fill(~M_cat, -1e9)
            loss = F.cross_entropy(scaled, T_cat)
            loss.backward()
            opt.step()

        best_t = float(torch.exp(log_t.detach().clamp(log_min, log_max)).item())
        temperatures[s] = best_t
        with torch.no_grad():
            scaled_final = (L_cat / best_t).masked_fill(~M_cat, -1e9)
            nll_after[s] = float(F.cross_entropy(scaled_final, T_cat).item())
            ece_after[s] = compute_ece(scaled_final, T_cat, M_cat)

    if apply_to_model:
        with torch.no_grad():
            for s, temp in temperatures.items():
                model.domain_temp_scale[s] = 1.0 / float(temp)

    if was_training:
        model.train()

    return {
        "temperatures": temperatures,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
    }


# ============================================================================
# Automatic Epoch-1 Attention-Wakeup Gate (Section 4)
# ============================================================================

@dataclass
class WakeupGateReport:
    """Structured Epoch-1 Attention-Wakeup diagnostic report."""

    passed: bool
    hard_alarm: bool
    alarms: List[str] = field(default_factory=list)
    world_ablation_flip_pct: float = 0.0        # Macro-avg flip across present domains (0..100%)
    world_ablation_flip_overall_pct: float = 0.0
    world_ablation_flip_combat_pct: Optional[float] = None
    mean_abs_logit_diff: float = 0.0            # Mean |logits(W_real) - logits(W_zero)| on legal cands
    world_shuffle_flip_pct: float = 0.0         # Cross-sample shuffled world flip (0..100%)
    attn_entropy_mean: Optional[float] = None   # Normalized entropy H / log(L_valid)
    attn_entropy_min: Optional[float] = None
    attn_entropy_max: Optional[float] = None
    max_emp_attn_mass: Optional[float] = None
    spatial_bias_std: Optional[float] = None
    spatial_decay_head_frac: Optional[float] = None
    macro_top1_pct: float = 0.0
    overall_top1_pct: float = 0.0
    legal_action_pct: float = 100.0
    ece: float = 0.0
    per_domain_top1: Dict[str, float] = field(default_factory=dict)
    per_domain_ablation_flip: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _attention_entropy_and_emp_stats(
    attn_tensors: Sequence[torch.Tensor],
    key_mask: torch.Tensor,
    query_mask: torch.Tensor,
) -> Tuple[List[float], float]:
    """Compute per-head normalized attention entropy and max `[EMP]` mass."""
    entropies: List[float] = []
    max_emp = 0.0
    if not attn_tensors:
        return entropies, max_emp

    k_valid_count = key_mask.to(dtype=torch.float32).sum(dim=-1).clamp(min=2.0)  # [B]
    log_l = torch.log(k_valid_count).view(-1, 1, 1)  # [B, 1, 1]
    q_m = query_mask.to(dtype=torch.bool).unsqueeze(1)  # [B, 1, Q]

    for attn in attn_tensors:
        # attn: [B, H, Q, K]
        p = attn.float().clamp(min=1e-9)
        h_raw = -(p * torch.log(p)).sum(dim=-1)  # [B, H, Q]
        h_norm = h_raw / log_l  # [B, H, Q]
        emp_mass = attn.float()[..., WORLD_SLOT_EMP]  # [B, H, Q]

        H = attn.shape[1]
        for head in range(H):
            qm_h = q_m[:, 0, :]
            if bool(qm_h.any().item()):
                entropies.append(float(h_norm[:, head, :][qm_h].mean().item()))
                emp_h = float(emp_mass[:, head, :][qm_h].mean().item())
                max_emp = max(max_emp, emp_h)
    return entropies, max_emp


def check_attention_wakeup_gates(
    model: _CivFormerBase,
    batches: Sequence[Dict[str, torch.Tensor]],
    *,
    map_w: int = 0,
    ablation_pass_pct: float = 20.0,
    ablation_alarm_pct: float = 10.0,
    shuffle_pass_pct: float = 15.0,
    shuffle_alarm_pct: float = 8.0,
) -> WakeupGateReport:
    """Run the mandatory Epoch-1 Attention-Wakeup Health Gates on validation batches."""
    was_training = model.training
    model.eval()

    per_sub_correct: Dict[int, int] = {s: 0 for s in range(N_SUBSYSTEMS)}
    per_sub_total: Dict[int, int] = {s: 0 for s in range(N_SUBSYSTEMS)}
    per_sub_ablation_flips: Dict[int, int] = {s: 0 for s in range(N_SUBSYSTEMS)}

    total_samples = 0
    total_legal = 0
    total_ablation_flips = 0
    total_shuffle_flips = 0
    logit_diff_sum = 0.0
    logit_diff_count = 0

    all_entropies: List[float] = []
    max_emp_mass = 0.0
    ece_weighted_sum = 0.0

    with torch.no_grad():
        for batch in batches:
            B = int(batch["world_feat"].shape[0])
            if B == 0:
                continue

            # 1. Real World forward (capturing attention weights for entropy diagnostics)
            H_real, _mem, _plan = model.encode_world(
                batch["world_feat"],
                batch["world_type"],
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["world_rel"],
                None,
                map_w=map_w,
                capture_attn=True,
            )
            logits_real = model.score_actions(
                H_real,
                batch["world_mask"],
                batch["world_hex_qr"],
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
                map_w=map_w,
                capture_attn=True,
            )

            # Collect attention entropy stats (PureCivFormer has non-empty _last_*_attns)
            if getattr(model, "_last_world_attns", None):
                w_ents, w_emp = _attention_entropy_and_emp_stats(
                    model._last_world_attns, batch["world_mask"], batch["world_mask"]
                )
                all_entropies.extend(w_ents)
                max_emp_mass = max(max_emp_mass, w_emp)
            if getattr(model, "_last_action_attns", None):
                kv_mask = torch.cat(
                    [batch["world_mask"].to(dtype=torch.bool), torch.ones(B, 1, device=batch["world_mask"].device, dtype=torch.bool)],
                    dim=1,
                )
                a_ents, a_emp = _attention_entropy_and_emp_stats(
                    model._last_action_attns, kv_mask, batch["cand_mask"]
                )
                all_entropies.extend(a_ents)
                max_emp_mass = max(max_emp_mass, a_emp)

            # 2. World-Ablated forward (`W_zero`: zeroed world features + non-special slots masked out)
            w_feat_zero = torch.zeros_like(batch["world_feat"])
            w_mask_zero = torch.zeros_like(batch["world_mask"])
            w_mask_zero[:, :3] = batch["world_mask"][:, :3]
            w_qr_zero = torch.full_like(batch["world_hex_qr"], -1)
            w_rel_zero = torch.full_like(batch["world_rel"], 3)

            H_zero, _, _ = model.encode_world(
                w_feat_zero,
                batch["world_type"],
                w_mask_zero,
                w_qr_zero,
                w_rel_zero,
                None,
                map_w=map_w,
            )
            logits_zero = model.score_actions(
                H_zero,
                w_mask_zero,
                w_qr_zero,
                batch["act_feat"],
                batch["act_qr"],
                batch["sub_id"],
                batch["cand_feat"],
                batch["cand_verb"],
                batch["cand_ptr"],
                batch["cand_rel_qr"],
                batch["cand_mask"],
                map_w=map_w,
            )

            # 3. Cross-Sample World-Shuffle forward (derangement via roll by 1)
            if B > 1:
                H_shuf = torch.roll(H_real, shifts=1, dims=0)
                wm_shuf = torch.roll(batch["world_mask"], shifts=1, dims=0)
                wqr_shuf = torch.roll(batch["world_hex_qr"], shifts=1, dims=0)
                logits_shuf = model.score_actions(
                    H_shuf,
                    wm_shuf,
                    wqr_shuf,
                    batch["act_feat"],
                    batch["act_qr"],
                    batch["sub_id"],
                    batch["cand_feat"],
                    batch["cand_verb"],
                    batch["cand_ptr"],
                    batch["cand_rel_qr"],
                    batch["cand_mask"],
                    map_w=map_w,
                )
            else:
                logits_shuf = logits_zero

            pred_real = logits_real.argmax(dim=-1)
            pred_zero = logits_zero.argmax(dim=-1)
            pred_shuf = logits_shuf.argmax(dim=-1)
            legal_mask = batch["cand_mask"].to(dtype=torch.bool)

            # Check legality of argmax predictions
            picked_legal = legal_mask.gather(1, pred_real.unsqueeze(-1)).squeeze(-1)
            total_legal += int(picked_legal.sum().item())

            abs_diff = (logits_real.float() - logits_zero.float()).abs()
            logit_diff_sum += float(abs_diff[legal_mask].sum().item())
            logit_diff_count += int(legal_mask.sum().item())

            ablation_flipped = pred_real != pred_zero
            shuffle_flipped = pred_real != pred_shuf
            correct = pred_real == batch["chosen_idx"]

            total_samples += B
            total_ablation_flips += int(ablation_flipped.sum().item())
            total_shuffle_flips += int(shuffle_flipped.sum().item())
            ece_weighted_sum += B * compute_ece(logits_real, batch["chosen_idx"], legal_mask)

            subs = batch["sub_id"].cpu().tolist()
            corr_l = correct.cpu().tolist()
            flip_l = ablation_flipped.cpu().tolist()
            for s, c_ok, f_ok in zip(subs, corr_l, flip_l):
                per_sub_total[s] += 1
                if c_ok:
                    per_sub_correct[s] += 1
                if f_ok:
                    per_sub_ablation_flips[s] += 1

    if was_training:
        model.train()

    # Aggregate per-domain accuracy & flip rates
    per_domain_top1: Dict[str, float] = {}
    per_domain_flip: Dict[str, float] = {}
    present_subs: List[int] = []
    for s in range(N_SUBSYSTEMS):
        tot = per_sub_total[s]
        if tot > 0:
            present_subs.append(s)
            per_domain_top1[SUBSYSTEM_NAMES[s]] = 100.0 * per_sub_correct[s] / float(tot)
            per_domain_flip[SUBSYSTEM_NAMES[s]] = 100.0 * per_sub_ablation_flips[s] / float(tot)

    macro_top1 = float(np.mean(list(per_domain_top1.values()))) if per_domain_top1 else 0.0
    macro_flip = float(np.mean(list(per_domain_flip.values()))) if per_domain_flip else 0.0
    overall_top1 = 100.0 * sum(per_sub_correct.values()) / float(max(total_samples, 1))
    overall_flip = 100.0 * total_ablation_flips / float(max(total_samples, 1))
    shuffle_flip = 100.0 * total_shuffle_flips / float(max(total_samples, 1))
    legal_pct = 100.0 * total_legal / float(max(total_samples, 1))
    mean_abs_diff = logit_diff_sum / float(max(logit_diff_count, 1))
    ece = ece_weighted_sum / float(max(total_samples, 1))

    combat_tot = sum(per_sub_total[s] for s in COMBAT_DOMAIN_IDS)
    combat_flip: Optional[float] = None
    if combat_tot > 0:
        combat_flip = 100.0 * sum(per_sub_ablation_flips[s] for s in COMBAT_DOMAIN_IDS) / float(combat_tot)

    # Spatial bias stats (for PureCivFormer)
    spatial_params = model.get_spatial_bias_parameters()
    spatial_std: Optional[float] = None
    spatial_decay_frac: Optional[float] = None
    if spatial_params:
        all_geom = torch.cat([p.detach().float().reshape(-1) for p in spatial_params], dim=0)
        spatial_std = float(all_geom.std().item())
        decaying_heads = 0
        total_heads = 0
        for p in spatial_params:
            # p: [H, 11, 7]
            p_f = p.detach().float()
            near = p_f[:, 0:3, :6].mean(dim=(1, 2))
            far = p_f[:, 6:10, :6].mean(dim=(1, 2))
            decaying_heads += int((near > far).sum().item())
            total_heads += int(p_f.shape[0])
        spatial_decay_frac = decaying_heads / float(max(total_heads, 1))

    ent_mean: Optional[float] = float(np.mean(all_entropies)) if all_entropies else None
    ent_min: Optional[float] = float(np.min(all_entropies)) if all_entropies else None
    ent_max: Optional[float] = float(np.max(all_entropies)) if all_entropies else None
    emp_mass_out: Optional[float] = float(max_emp_mass) if all_entropies else None

    # Evaluate pass / hard-alarm rules from Section 4
    alarms: List[str] = []
    hard_alarm = False
    passed = True

    if macro_flip < ablation_alarm_pct:
        hard_alarm = True
        passed = False
        alarms.append(f"HARD_ALARM: world_ablation_flip_pct={macro_flip:.1f}% < {ablation_alarm_pct:.1f}%")
    elif macro_flip < ablation_pass_pct:
        passed = False
        alarms.append(f"FAIL: world_ablation_flip_pct={macro_flip:.1f}% < {ablation_pass_pct:.1f}%")

    if shuffle_flip < shuffle_alarm_pct:
        hard_alarm = True
        passed = False
        alarms.append(f"HARD_ALARM: world_shuffle_flip_pct={shuffle_flip:.1f}% < {shuffle_alarm_pct:.1f}%")
    elif shuffle_flip < shuffle_pass_pct:
        passed = False
        alarms.append(f"FAIL: world_shuffle_flip_pct={shuffle_flip:.1f}% < {shuffle_pass_pct:.1f}%")

    if ent_min is not None and ent_max is not None and emp_mass_out is not None:
        if ent_min < 0.20 or ent_max > 0.90 or emp_mass_out > 0.90:
            hard_alarm = True
            passed = False
            alarms.append(
                f"HARD_ALARM: attn_entropy=[{ent_min:.3f}, {ent_max:.3f}], max_emp_mass={emp_mass_out:.3f}"
            )
        elif ent_min < 0.30 or ent_max > 0.85:
            passed = False
            alarms.append(f"WARN_ENTROPY: attn_entropy=[{ent_min:.3f}, {ent_max:.3f}] outside [0.30, 0.85]")

    if spatial_std is not None:
        if spatial_std < 0.03:
            hard_alarm = True
            passed = False
            alarms.append(f"HARD_ALARM: spatial_bias_std={spatial_std:.4f} < 0.03")
        elif spatial_std <= 0.10:
            passed = False
            alarms.append(f"FAIL: spatial_bias_std={spatial_std:.4f} <= 0.10")

    if legal_pct < 98.5:
        hard_alarm = True
        passed = False
        alarms.append(f"HARD_ALARM: legal_action_pct={legal_pct:.2f}% < 98.5%")

    return WakeupGateReport(
        passed=passed,
        hard_alarm=hard_alarm,
        alarms=alarms,
        world_ablation_flip_pct=macro_flip,
        world_ablation_flip_overall_pct=overall_flip,
        world_ablation_flip_combat_pct=combat_flip,
        mean_abs_logit_diff=mean_abs_diff,
        world_shuffle_flip_pct=shuffle_flip,
        attn_entropy_mean=ent_mean,
        attn_entropy_min=ent_min,
        attn_entropy_max=ent_max,
        max_emp_attn_mass=emp_mass_out,
        spatial_bias_std=spatial_std,
        spatial_decay_head_frac=spatial_decay_frac,
        macro_top1_pct=macro_top1,
        overall_top1_pct=overall_top1,
        legal_action_pct=legal_pct,
        ece=ece,
        per_domain_top1=per_domain_top1,
        per_domain_ablation_flip=per_domain_flip,
    )


# ============================================================================
# Fast PyTorch BC Warm-Start Trainer
# ============================================================================

@dataclass
class BCTrainConfig:
    """Hyperparameters for PureCivFormer / DeepSetsPoolNet BC warm-start."""

    epochs: int = 3
    batch_size: int = 4096
    steps_per_epoch: Optional[int] = None
    peak_lr: float = 5e-4
    min_lr: float = 5e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    domain_alpha: float = 0.45
    min_per_domain: int = 64
    aux_weight: float = 0.25
    mask_recon_weight: float = 0.10
    mask_recon_prob: float = 0.15
    world_token_dropout: float = 0.10
    cand_feat_dropout: float = 0.15
    permute_entities: bool = True
    awbc_start_epoch: int = 2
    awbc_target_ess: float = 0.50
    use_bf16: bool = False
    map_w: int = 0
    calibrate_temps: bool = True
    seed: int = 42


def _build_adamw_param_groups(model: nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    """Apply `weight_decay` to 2D+ linear weights only; `0.0` to norms, embeddings, biases."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "norm" in name
            or "emb" in name
            or "bias" in name
            or "basis" in name
            or "seeds" in name
            or "domain_temp_scale" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class PureCivFormerBCTrainer:
    """End-to-end BC warm-start trainer with AWBC, calibration & Epoch-1 wakeup gates."""

    def __init__(
        self,
        model: _CivFormerBase,
        config: Optional[BCTrainConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.cfg = config or BCTrainConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            _build_adamw_param_groups(self.model, self.cfg.weight_decay),
            lr=self.cfg.peak_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        self.global_step: int = 0
        self.rng = np.random.default_rng(self.cfg.seed)

    def _lr_for_step(self, step: int, total_steps: int) -> float:
        warmup = min(self.cfg.warmup_steps, max(total_steps // 4, 1))
        if step < warmup:
            return self.cfg.peak_lr * float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(total_steps - warmup, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr + (self.cfg.peak_lr - self.cfg.min_lr) * cosine

    def _refresh_awbc_weights(self, dataset: PureCivFormerBCDataset) -> Tuple[float, float]:
        """Compute `A = G_lambda - V_win(s)` via current HL-Gauss critic and update macro AWBC weights."""
        self.model.eval()
        n = len(dataset)
        adv = np.zeros(n, dtype=np.float64)
        is_macro = np.zeros(n, dtype=bool)
        macro_set = set(MACRO_DOMAIN_IDS)

        # Evaluate unique epochs once to avoid redundant world encodes
        epoch_v_win = np.zeros(len(dataset.epochs), dtype=np.float64)
        chunk = max(1, min(256, self.cfg.batch_size))
        with torch.no_grad():
            for start in range(0, len(dataset.epochs), chunk):
                eps = dataset.epochs[start : start + chunk]
                wf = torch.from_numpy(np.stack([e.world_feat for e in eps])).to(self.device)
                wt = torch.from_numpy(np.stack([e.world_type for e in eps])).to(self.device)
                wm = torch.from_numpy(np.stack([e.world_mask for e in eps])).to(self.device)
                wqr = torch.from_numpy(np.stack([e.world_hex_qr for e in eps])).to(self.device)
                wrel = torch.from_numpy(np.stack([e.world_rel for e in eps])).to(self.device)
                H_w, mem_next, _ = self.model.encode_world(wf, wt, wm, wqr, wrel, None, map_w=self.cfg.map_w)
                aux = self.model.compute_critic_and_aux(H_w, wm, mem_next)
                epoch_v_win[start : start + len(eps)] = aux["v_win"].float().cpu().numpy()

        for i, dec in enumerate(dataset.decisions):
            if dec.sub_id in macro_set and dec.has_return:
                is_macro[i] = True
                adv[i] = float(dec.return_lambda) - float(epoch_v_win[dec.epoch_idx])

        weights, beta, ess = compute_clipped_awbc_weights(
            adv, is_macro, target_ess=self.cfg.awbc_target_ess
        )
        dataset.awbc_weights = weights
        self.model.train()
        return beta, ess

    def _build_val_batches(
        self,
        val_dataset: PureCivFormerBCDataset,
        max_batches: int = 8,
    ) -> List[Dict[str, torch.Tensor]]:
        bs = min(self.cfg.batch_size, max(len(val_dataset), 1))
        n_total = len(val_dataset)
        batches: List[Dict[str, torch.Tensor]] = []
        for start in range(0, n_total, bs):
            if len(batches) >= max_batches:
                break
            idxs = list(range(start, min(start + bs, n_total)))
            batches.append(
                collate_bc_batch(
                    val_dataset,
                    idxs,
                    device=self.device,
                    permute_entities=False,
                    world_token_dropout=0.0,
                    mask_recon_prob=0.0,
                )
            )
        return batches

    def fit(
        self,
        train_dataset: PureCivFormerBCDataset,
        val_dataset: Optional[PureCivFormerBCDataset] = None,
        on_epoch_end: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Train BC warm-start across `cfg.epochs` and run Epoch-1 Attention-Wakeup Gates."""
        import concurrent.futures as _cf
        import time as _time

        if val_dataset is None:
            val_dataset = train_dataset

        sampler = DomainBalancedBatchSampler(
            train_dataset,
            batch_size=self.cfg.batch_size,
            alpha=self.cfg.domain_alpha,
            min_per_domain=self.cfg.min_per_domain,
            steps_per_epoch=self.cfg.steps_per_epoch,
            seed=self.cfg.seed,
        )
        total_steps = max(1, self.cfg.epochs * len(sampler))
        val_batches = self._build_val_batches(val_dataset)

        use_amp = bool(self.cfg.use_bf16 and self.device.type == "cuda")
        history: List[Dict[str, Any]] = []
        epoch1_gate: Optional[WakeupGateReport] = None
        last_gate: Optional[WakeupGateReport] = None

        for epoch in range(1, self.cfg.epochs + 1):
            t_ep = _time.perf_counter()
            awbc_beta = 1.0
            awbc_ess = 1.0
            if epoch >= self.cfg.awbc_start_epoch:
                awbc_beta, awbc_ess = self._refresh_awbc_weights(train_dataset)

            self.model.train()
            ep_metrics: Dict[str, float] = {
                "loss_total": 0.0,
                "loss_policy": 0.0,
                "loss_val": 0.0,
                "loss_clock_vts": 0.0,
                "loss_ent_aux": 0.0,
                "loss_mask_recon": 0.0,
                "top1": 0.0,
            }
            steps_run = 0

            # Overlap CPU batch collation with GPU BF16 forward/backward via 2-worker prefetch!
            idx_list = list(sampler)
            def _collate_cpu(args_pair):
                b_idx, b_seed = args_pair
                return collate_bc_batch(
                    train_dataset,
                    b_idx,
                    device=torch.device("cpu"),
                    permute_entities=self.cfg.permute_entities,
                    world_token_dropout=self.cfg.world_token_dropout,
                    mask_recon_prob=self.cfg.mask_recon_prob,
                    rng=np.random.default_rng(b_seed),
                )

            base_seed = int(self.cfg.seed) * 100003 + epoch * 9973
            with _cf.ThreadPoolExecutor(max_workers=2) as pf_ex:
                in_flight = []
                next_submit = 0
                while next_submit < min(3, len(idx_list)):
                    in_flight.append(pf_ex.submit(_collate_cpu, (idx_list[next_submit], base_seed + next_submit)))
                    next_submit += 1

                for s_i in range(len(idx_list)):
                    batch_cpu = in_flight.pop(0).result()
                    if next_submit < len(idx_list):
                        in_flight.append(pf_ex.submit(_collate_cpu, (idx_list[next_submit], base_seed + next_submit)))
                        next_submit += 1

                    batch = {
                        k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                        for k, v in batch_cpu.items()
                    }
                    lr = self._lr_for_step(self.global_step, total_steps)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = lr

                    self.optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                        loss, step_m = compute_bc_losses(
                            self.model,
                            batch,
                            cand_feat_dropout=self.cfg.cand_feat_dropout,
                            aux_weight=self.cfg.aux_weight,
                            mask_recon_weight=self.cfg.mask_recon_weight,
                            map_w=self.cfg.map_w,
                        )

                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()

                    self.global_step += 1
                    steps_run += 1
                    for k, v in step_m.items():
                        ep_metrics[k] += v

                    if steps_run % 200 == 0 or steps_run == len(idx_list):
                        dt_ep = _time.perf_counter() - t_ep
                        print(
                            f"  [bc ep={epoch}/{self.cfg.epochs} step={steps_run}/{len(idx_list)} {dt_ep:.1f}s] "
                            f"loss={ep_metrics['loss_total']/steps_run:.4f} "
                            f"pol={ep_metrics['loss_policy']/steps_run:.4f} "
                            f"top1={100.0*ep_metrics['top1']/steps_run:.1f}% lr={lr:.2e}",
                            flush=True,
                        )

            for k in ep_metrics:
                ep_metrics[k] /= float(max(steps_run, 1))

            gate = check_attention_wakeup_gates(self.model, val_batches, map_w=self.cfg.map_w)
            if epoch == 1:
                epoch1_gate = gate
            last_gate = gate

            ep_rec = {
                "epoch": epoch,
                "steps": steps_run,
                "awbc_beta": awbc_beta,
                "awbc_ess": awbc_ess,
                **ep_metrics,
                "val_macro_top1_pct": gate.macro_top1_pct,
                "val_ablation_flip_pct": gate.world_ablation_flip_pct,
                "val_shuffle_flip_pct": gate.world_shuffle_flip_pct,
                "wakeup_passed": gate.passed,
                "wakeup_hard_alarm": gate.hard_alarm,
            }
            history.append(ep_rec)
            print(
                f"  [bc ep={epoch} DONE {_time.perf_counter()-t_ep:.1f}s] "
                f"val_macro_top1={gate.macro_top1_pct:.1f}% "
                f"ablation_flip={gate.world_ablation_flip_pct:.1f}% "
                f"shuffle_flip={gate.world_shuffle_flip_pct:.1f}% "
                f"wakeup_pass={gate.passed}",
                flush=True,
            )
            if on_epoch_end is not None:
                on_epoch_end(epoch, self.model, ep_rec, gate)

        calibration: Optional[Dict[str, Any]] = None
        if self.cfg.calibrate_temps:
            calibration = calibrate_domain_temperatures(
                self.model, val_batches, apply_to_model=True, map_w=self.cfg.map_w
            )
            last_gate = check_attention_wakeup_gates(self.model, val_batches, map_w=self.cfg.map_w)

        return {
            "history": history,
            "epoch1_gate": epoch1_gate,
            "final_gate": last_gate,
            "calibration": calibration,
        }


# ============================================================================
# Synthetic Multi-Domain BC Dataset Generator (For Verification & Benchmarks)
# ============================================================================

def make_synthetic_bc_dataset(
    n_epochs: int = 120,
    decisions_per_epoch: int = 4,
    seed: int = 123,
    k_choices: Tuple[int, ...] = (4, 6, 8),
) -> PureCivFormerBCDataset:
    """Create a synthetic multi-domain BC dataset across all 15 subsystems where the
    optimal action depends genuinely on world entity features + target pointers + hex geometry
    (NOT solvable from candidate features alone!).
    """
    rng = np.random.default_rng(seed)
    default_wt = _default_world_types()

    epochs: List[WorldEpochRecord] = []
    decisions: List[DecisionRecord] = []

    for e in range(n_epochs):
        game_id = e // 6
        turn = (e % 6) * 20 + 10
        wf = np.zeros((L_WORLD, D_WORLD_IN), dtype=np.float32)
        wm = np.zeros(L_WORLD, dtype=bool)
        wqr = np.full((L_WORLD, 2), -1, dtype=np.int32)
        wrel = np.full((L_WORLD, L_WORLD), 3, dtype=np.uint8)

        # Special tokens [EMP], [MEM], [PLAN]
        wm[:3] = True
        emp_war_mode = float(rng.choice([-1.0, 1.0]))
        emp_sci_mode = float(rng.choice([-1.0, 1.0]))
        wf[WORLD_SLOT_EMP, 0] = turn / 300.0
        wf[WORLD_SLOT_EMP, 1] = emp_war_mode
        wf[WORLD_SLOT_EMP, 2] = emp_sci_mode
        wf[WORLD_SLOT_EMP, 3:] = rng.normal(0.0, 0.5, size=D_WORLD_IN - 3).astype(np.float32)
        wrel[:3, :3] = 0

        # Populate representative entities across slot groups with spatial hex coords
        active_slots: List[int] = []
        for start, end, count, rel_code in (
            (3, 15, 4, 0),   # Own cities
            (15, 23, 3, 1),  # Enemy cities
            (23, 28, 3, 2),  # Opponent civs
            (28, 32, 2, 3),  # City-states
            (32, 46, 5, 0),  # Own units
            (46, 58, 5, 1),  # Enemy units
            (58, 62, 3, 3),  # Settle sites
        ):
            for s in range(start, start + count):
                wm[s] = True
                active_slots.append(s)
                wf[s] = rng.normal(0.0, 1.0, size=D_WORLD_IN).astype(np.float32)
                if start not in (23,):  # spatial entities have valid (q, r >= 0)
                    wqr[s, 0] = int(rng.integers(0, 24))
                    wqr[s, 1] = int(rng.integers(0, 16))
                wrel[s, :] = rel_code
                wrel[:, s] = rel_code

        ent_aux = np.full((L_WORLD, N_ENTITY_AUX_TARGETS), -1, dtype=np.int8)
        for s in active_slots:
            if 32 <= s < 58:
                ent_aux[s, 0] = int(wf[s, 0] > 0.0)
            elif 3 <= s < 23:
                ent_aux[s, 1] = int(wf[s, 1] > 0.0)
            elif 23 <= s < 28:
                ent_aux[s, 2] = int(wf[s, 2] > 0.0)
            elif 58 <= s < 62:
                ent_aux[s, 3] = int(wf[s, 3] > 0.0)

        target_v_win = float(np.clip(0.5 * emp_war_mode + 0.4 * emp_sci_mode + 0.1 * wf[3, 0], -1.2, 1.2))
        target_v_shape = float(np.clip(0.3 * wf[3, 1] - 0.2 * wf[46, 0], -0.55, 0.55))

        epochs.append(
            WorldEpochRecord(
                epoch_id=e,
                game_id=game_id,
                turn=turn,
                world_feat=wf,
                world_type=default_wt.copy(),
                world_mask=wm,
                world_hex_qr=wqr,
                world_rel=wrel,
                target_v_win=target_v_win,
                target_v_shape=target_v_shape,
                target_rank=int(0 if target_v_win > 0.2 else 3),
                target_win_type=int(0 if emp_war_mode > 0 else 1),
                target_clock=float(np.clip(0.8 - 0.2 * target_v_win, 0.1, 1.0)),
                target_vts_t25=float(np.clip(0.5 + 0.25 * target_v_win, 0.0, 1.0)),
                target_vts_t50=float(np.clip(0.5 + 0.30 * target_v_win, 0.0, 1.0)),
                target_plan=int(5 if emp_war_mode > 0 else (1 if emp_sci_mode > 0 else 0)),
                num_cities=int(rng.integers(2, 6)),
                num_wonders_owned=int(rng.integers(0, 3)),
                target_ent_aux=ent_aux,
            )
        )

        # Generate decisions cycling across all 15 subsystems
        for d_i in range(decisions_per_epoch):
            sub_id = (e * decisions_per_epoch + d_i) % N_SUBSYSTEMS
            k = int(k_choices[(e + d_i) % len(k_choices)])
            act_slot = active_slots[d_i % len(active_slots)]
            act_qr = wqr[act_slot].copy() if wqr[act_slot, 1] >= 0 else np.array([5, 5], dtype=np.int32)
            act_feat = rng.normal(0.0, 0.3, size=D_ACT_IN).astype(np.float32)

            # Candidate features are deliberately symmetric noise; the ground-truth label depends
            # strictly on the pointed world entity's features + empire posture!
            cand_feat = rng.normal(0.0, 0.25, size=(k, D_CAND_IN)).astype(np.float32)
            cand_verb = (np.arange(k, dtype=np.int64) + sub_id * 3) % N_VERBS
            ptrs = rng.choice(active_slots, size=k, replace=(k > len(active_slots))).astype(np.int64)
            cand_rel_qr = np.zeros((k, 2), dtype=np.int32)

            scores = np.zeros(k, dtype=np.float32)
            for ci in range(k):
                p = int(ptrs[ci])
                if wqr[p, 1] >= 0:
                    cand_rel_qr[ci] = (wqr[p] - act_qr).astype(np.int32)
                else:
                    cand_rel_qr[ci] = np.array([NON_SPATIAL_REL_SENTINEL, NON_SPATIAL_REL_SENTINEL], dtype=np.int32)
                # World-entity-dependent ground truth: interacts [EMP] war/sci mode with entity features!
                scores[ci] = (
                    2.5 * emp_war_mode * wf[p, 0]
                    + 2.0 * emp_sci_mode * wf[p, 1]
                    + 1.5 * wf[p, 2]
                    + 0.1 * cand_feat[ci, 0]
                )

            chosen = int(np.argmax(scores))
            decisions.append(
                DecisionRecord(
                    epoch_idx=e,
                    sub_id=sub_id,
                    chosen_idx=chosen,
                    cand_feat=cand_feat,
                    cand_verb=cand_verb,
                    cand_ptr=ptrs,
                    cand_rel_qr=cand_rel_qr,
                    act_feat=act_feat,
                    act_qr=act_qr,
                    is_wonder_choice=(sub_id == 1 and chosen == 0),
                    return_lambda=float(target_v_win + rng.normal(0.0, 0.15)),
                    has_return=True,
                )
            )

    return PureCivFormerBCDataset(epochs, decisions)
