#!/usr/bin/env python3
"""Pure-NumPy `COEV1BIN` Actor-Side Pre-Parser & Zero-Copy Learner Ingest Codec.

Zero PyTorch dependency! Runs on pure-NumPy CPU actor VMs to pre-parse finished
Civ V episodes directly on `/dev/shm/ep_*` into a compact, 8-byte-aligned, ragged
binary wire format (`COEV1BIN`), and unpacks zero-copy via `np.frombuffer(memoryview(...))`
on the learner HTTP handler in <1 ms (bypassing ProcessPoolExecutor and pickle).

Binary Wire Format (`COEV1BIN` schema_version=1):
  - Bytes 0..8:             b"COEV1BIN" (8B magic)
  - Bytes 8..12:            uint32 little-endian `hdr_len` (space-padded so (12 + hdr_len) % 8 == 0)
  - Bytes 12..12+hdr_len:   UTF-8 JSON manifest (`schema_version`, `match_spec`, `player_stats`,
                            `asi_stats`, `nn_won`, `winner_player`, ragged `arrays` specs
                            `[name, dtype, shape, offset, nbytes]`, raw `minor_streams` byte
                            slice specs for `cs`/`barb`/`tact`/`diplo`/`civics` + record counts)
  - Bytes 12+hdr_len..end:  8-byte-aligned contiguous binary payload (every array/blob starts at an
                            8-byte-aligned offset relative to `payload_base = 12 + hdr_len`).

Major candidate arrays (`flat_base` [sum_K], `flat_cands` [sum_K, 24]) are stored RAGGED (unpadded),
cutting wire and RAM size by ~2.5x versus padded `[N, 16, 24]` while expanding bit-identically
(`np.array_equal == True`) on kept rows only inside `_assemble_major_tensors`.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import struct
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from civ_ai.civ5.training.dataset import (
    CVTRAJ_MAGIC,
    D_C,
    D_M,
    D_S,
    D_Z,
    ENT1_HEADER_STRUCT,
    ENT1_MAGIC,
    ENT_D_CITY,
    ENT_D_OPP,
    ENT_D_UNIT,
    ENT_K_CITY_MAX,
    ENT_K_OPP_MAX,
    ENT_K_UNIT_MAX,
    MAX_CANDS,
    MAX_HOOKS,
    NUM_CIVS,
    NUM_HOOKS,
    TRAJ_HEADER_STRUCT_V2,
    _CAND_MASK_LUT_V2,
    _CAND_STRIDE_FLOATS_V2,
    _FIXED_PAYLOAD_FLOATS_V2,
    _TRAJ_SCAN_PT_STRUCT_V2,
    _TRAJ_SCAN_STRUCT_V2,
    _U32_STRUCT,
    _extract_ent1_tables,
    compute_aux_targets_v3,
    compute_decomposed_returns_v2,
    compute_effective_terminal_r_win,
    parse_game_outcomes_v2,
    write_ent1_record,
)

# ---------------------------------------------------------------------------
# Wire Format & Binary Contract Constants (Zero Torch Dependency)
# ---------------------------------------------------------------------------
COEV1_MAGIC = b"COEV1BIN"
COEV1_SCHEMA_VERSION = 1
COEV1_SCHEMA_VERSION_V2 = 2
_COEV1_HDR_STRUCT = struct.Struct("<8sI")
assert _COEV1_HDR_STRUCT.size == 12
_PAD_ZEROS = tuple(b"\x00" * i for i in range(8))

D_SCENARIO_CTX = 4
V3_D_S_EMPIRE = 36

# Minor binary stream magic & packed record geometry (matches C++ headers byte-for-byte)
MTR1_MAGIC = 0x3152544D  # "MTR1" (CS & Barbarian)
TTR1_MAGIC = 0x31525454  # "TTR1" (Tactical Micro)
TTR2_MAGIC = 0x32525454  # "TTR2" (Tactical Micro + strat_m[32])
DTR1_MAGIC = 0x31525444  # "DTR1" (Diplomacy)
DTR2_MAGIC = 0x32525444  # "DTR2" (Diplomacy + strat_m[32])
CFR1_MAGIC = 0x31524643  # "CFR1" (Civics / Faith / World Congress)
ETR1_MAGIC = 0x31525445  # "ETR1" (Economic & Great Person)
_D_STRAT = 32

ROLE_CITY_STATE = 0
ROLE_BARBARIAN = 1

_MTR1_MAX_CANDS = 16
_MTR1_FIXED_FLOATS = 24 + 8       # D_S(24) + D_OUTCOME(8)
_MTR1_CAND_STRIDE = 1 + 16        # base_score(1) + D_C(16)

_TTR1_MAX_CANDS = 16
_TTR1_FIXED_FLOATS = 24 + 8       # D_S(24) + D_OUTCOME(8)
_TTR1_CAND_STRIDE = 1 + 16        # base_score(1) + D_C(16)

_DTR1_MAX_CANDS = 8
_DTR1_FIXED_FLOATS = 24 + 10 + 10 # D_S(24) + D_Z(10) + D_OUTCOME(10)
_DTR1_CAND_STRIDE = 1 + 16        # base_score(1) + D_C(16)

_CFR1_MAX_CANDS = 16
_CFR1_FIXED_FLOATS = 24 + 10 + 10 # D_S(24) + D_Z(10) + D_OUTCOME(10)
_CFR1_CAND_STRIDE = 1 + 16        # base_score(1) + D_C(16)

_ETR1_MAX_CANDS = 16
_ETR1_FIXED_FLOATS = 24 + 10 + 10 # D_S(24) + D_Z(10) + D_OUTCOME(10)
_ETR1_CAND_STRIDE = 1 + 16        # base_score(1) + D_C(16)

_TRAJ_MAGIC_NC_STRUCT = struct.Struct("<I5xB")
_MTR1_MAGIC_ROLE_NC_STRUCT = struct.Struct("<I3xB1xB")

ERA_TO_NORM: Dict[str, float] = {
    "": 0.0,
    "ERA_ANCIENT": 0.0,
    "ERA_CLASSICAL": 0.25,
    "ERA_MEDIEVAL": 0.50,
    "ERA_RENAISSANCE": 0.75,
    "ERA_INDUSTRIAL": 1.0,
}

_ARCHETYPES_10D: Dict[str, np.ndarray] = {
    "Warmonger": np.array([0.36, 0.08, 0.08, 0.14, 0.05, 0.03, 0.12, 0.05, 0.05, 0.04], dtype=np.float32),
    "ScienceTurtle": np.array([0.04, 0.36, 0.05, 0.06, 0.10, 0.10, 0.03, 0.14, 0.06, 0.06], dtype=np.float32),
    "NavalRaider": np.array([0.16, 0.08, 0.36, 0.07, 0.10, 0.04, 0.07, 0.04, 0.04, 0.04], dtype=np.float32),
    "WideExpander": np.array([0.10, 0.10, 0.06, 0.36, 0.08, 0.05, 0.05, 0.06, 0.09, 0.05], dtype=np.float32),
    "DiploGold": np.array([0.04, 0.10, 0.08, 0.06, 0.34, 0.08, 0.04, 0.06, 0.04, 0.16], dtype=np.float32),
    "WonderCulture": np.array([0.04, 0.10, 0.04, 0.05, 0.08, 0.36, 0.03, 0.12, 0.10, 0.08], dtype=np.float32),
    "OpportunistBackstabber": np.array([0.16, 0.07, 0.06, 0.08, 0.10, 0.04, 0.34, 0.05, 0.04, 0.06], dtype=np.float32),
    "DefensiveFortress": np.array([0.05, 0.14, 0.05, 0.05, 0.08, 0.10, 0.03, 0.36, 0.08, 0.06], dtype=np.float32),
    "FaithZealot": np.array([0.08, 0.07, 0.04, 0.12, 0.06, 0.12, 0.04, 0.07, 0.35, 0.05], dtype=np.float32),
    "CityStatePatron": np.array([0.04, 0.09, 0.07, 0.05, 0.16, 0.10, 0.04, 0.06, 0.05, 0.34], dtype=np.float32),
}
for _aname, _avec in list(_ARCHETYPES_10D.items()):
    _ARCHETYPES_10D[_aname] = (_avec / _avec.sum()).astype(np.float32)

_ARCH10_NAMES = list(_ARCHETYPES_10D.keys())
_ARCH10_MAT = np.stack([_ARCHETYPES_10D[k] for k in _ARCH10_NAMES], axis=0)
_ASI_METRIC_KEYS = (
    "cities", "sci", "pop", "mil", "naval", "techs", "wars",
    "gold", "wonders", "policies", "tall", "faith", "cs", "caps",
)


# ---------------------------------------------------------------------------
# Pure-NumPy Parsed Episode Dataclasses (Shared by Actor & Learner)
# ---------------------------------------------------------------------------
@dataclass
class ParsedMajorTraj:
    """Columnar Major trajectory supporting BOTH compact ragged (`flat_base`/`flat_cands`/`cand_offsets`)
    and legacy padded (`base_scores`/`cands`/`cand_mask`) storage."""

    turn: np.ndarray            # [N] int32
    player_id: np.ndarray       # [N] int32
    civ_id: np.ndarray          # [N] int64
    hook_id: np.ndarray         # [N] int64
    num_cands: np.ndarray       # [N] int32
    chosen_idx: np.ndarray      # [N] int64
    temp: np.ndarray            # [N] float32
    log_prob: np.ndarray        # [N] float32
    z: np.ndarray               # [N, D_Z] float32
    s: np.ndarray               # [N, D_S] float32
    m: Optional[np.ndarray] = None              # [N, D_M] float32 (optional)
    # Padded representation (legacy path)
    base_scores: Optional[np.ndarray] = None    # [N, MAX_CANDS] float32
    cands: Optional[np.ndarray] = None          # [N, MAX_CANDS, D_C] float32
    cand_mask: Optional[np.ndarray] = None      # [N, MAX_CANDS] bool
    # Ragged representation (COEV1BIN zero-copy path)
    flat_base: Optional[np.ndarray] = None      # [sum_K] float32
    flat_cands: Optional[np.ndarray] = None     # [sum_K, D_C] float32
    cand_offsets: Optional[np.ndarray] = None   # [N + 1] int64
    # Optional v4 deduplicated ragged world-entity snapshot table (COEV1BIN schema_version=2)
    step_to_snap: Optional[np.ndarray] = None       # [N] int32 (-1 if no snapshot)
    ent_city_offsets: Optional[np.ndarray] = None   # [N_snap + 1] int64
    ent_opp_offsets: Optional[np.ndarray] = None    # [N_snap + 1] int64
    ent_unit_offsets: Optional[np.ndarray] = None   # [N_snap + 1] int64
    ent_cities_flat: Optional[np.ndarray] = None    # [sum_n_c, 16] float32
    ent_opps_flat: Optional[np.ndarray] = None      # [sum_n_o, 16] float32
    ent_units_flat: Optional[np.ndarray] = None     # [sum_n_u, 12] float32
    # Keeps owning COEV1BIN bytes alive while zero-copy numpy views reference it
    _owner_buf: Optional[bytes] = field(default=None, repr=False, compare=False)
    # Lazy cached argmax(base_scores) per row as uint8[N] for fast H4/H6 filtering across replay reuses
    _r3_default_cache: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def __len__(self) -> int:
        return int(self.turn.shape[0])

    @property
    def is_ragged(self) -> bool:
        return (
            self.flat_base is not None
            and self.flat_cands is not None
            and self.cand_offsets is not None
        )

    @property
    def has_entities(self) -> bool:
        return (
            self.step_to_snap is not None
            and self.ent_city_offsets is not None
            and self.ent_opp_offsets is not None
            and self.ent_unit_offsets is not None
            and self.ent_cities_flat is not None
            and self.ent_opps_flat is not None
            and self.ent_units_flat is not None
        )

    @property
    def num_entity_snaps(self) -> int:
        if not self.has_entities or self.ent_city_offsets is None:
            return 0
        return max(0, int(self.ent_city_offsets.shape[0]) - 1)

    @property
    def ent_snap_idx(self) -> Optional[np.ndarray]:
        return self.step_to_snap

    @property
    def ent_counts(self) -> Optional[np.ndarray]:
        if not self.has_entities:
            return None
        assert (
            self.ent_city_offsets is not None
            and self.ent_opp_offsets is not None
            and self.ent_unit_offsets is not None
        )
        return np.stack(
            [
                (self.ent_city_offsets[1:] - self.ent_city_offsets[:-1]).astype(np.int32),
                (self.ent_opp_offsets[1:] - self.ent_opp_offsets[:-1]).astype(np.int32),
                (self.ent_unit_offsets[1:] - self.ent_unit_offsets[:-1]).astype(np.int32),
            ],
            axis=1,
        )

    def get_r3_default(self) -> Optional[np.ndarray]:
        """Lazily compute and cache per-row r3 baseline argmax index as uint8[N]."""
        if self._r3_default_cache is not None:
            return self._r3_default_cache
        n = int(self.turn.shape[0])
        if n == 0:
            self._r3_default_cache = np.empty(0, dtype=np.uint8)
            return self._r3_default_cache
        if self.is_ragged:
            assert self.flat_base is not None and self.cand_offsets is not None
            nc = self.num_cands
            total_k = int(nc.sum())
            if total_k == 0:
                self._r3_default_cache = np.zeros(n, dtype=np.uint8)
                return self._r3_default_cache
            buf = np.full((n, MAX_CANDS), -1e9, dtype=np.float32)
            row_ids = np.repeat(np.arange(n, dtype=np.int64), nc)
            ends_out = np.cumsum(nc, dtype=np.int64)
            starts_out = ends_out - nc
            col_ids = np.arange(total_k, dtype=np.int64) - np.repeat(starts_out, nc)
            src_idx = np.repeat(self.cand_offsets[:-1], nc) + col_ids
            buf[row_ids, col_ids] = self.flat_base[src_idx]
            self._r3_default_cache = np.argmax(buf, axis=1).astype(np.uint8)
            return self._r3_default_cache
        if self.base_scores is not None and self.cand_mask is not None:
            b = np.where(self.cand_mask, self.base_scores, -1e9)
            self._r3_default_cache = np.argmax(b, axis=1).astype(np.uint8)
            return self._r3_default_cache
        return None


@dataclass
class ParsedRoleStream:
    role_name: str               # "citystate" or "barbarian"
    policy_id: str
    policy_version: int          # -1 if non-trainable / baseline
    records: List[Any]           # List[MinorTrajRecord] (empty when lazy raw_bytes)
    returns: np.ndarray          # float32 (empty when lazy raw_bytes)
    received_at: float
    # Optional lazy raw_bytes path (populated by COEV1BIN zero-copy unpack)
    raw_bytes: Optional[bytes] = None
    num_records: int = 0
    match_id: str = ""
    alive_at_end: Optional[Dict[int, bool]] = None
    max_game_turn: int = 0
    minor_gamma: float = 0.97


@dataclass
class ParsedTacticalStream:
    policy_id: str
    policy_version: int
    raw_bytes: bytes
    num_records: int
    received_at: float
    match_id: str = ""
    player_r_win: Dict[int, float] = field(default_factory=dict)
    cities_captured: Dict[int, int] = field(default_factory=dict)
    cities_lost: Dict[int, int] = field(default_factory=dict)
    major_mask: int = -1


@dataclass
class ParsedDiploStream:
    policy_id: str
    policy_version: int
    raw_bytes: bytes
    num_records: int
    received_at: float
    match_id: str = ""
    player_r_win: Dict[int, float] = field(default_factory=dict)
    cities_captured: Dict[int, int] = field(default_factory=dict)
    cities_lost: Dict[int, int] = field(default_factory=dict)
    major_mask: int = -1


@dataclass
class ParsedCivicsStream:
    policy_id: str
    policy_version: int
    raw_bytes: bytes
    num_records: int
    received_at: float
    match_id: str = ""
    player_r_win: Dict[int, float] = field(default_factory=dict)
    major_mask: int = -1


@dataclass
class ParsedEconStream:
    policy_id: str
    policy_version: int
    raw_bytes: bytes
    num_records: int
    received_at: float
    match_id: str = ""
    player_r_win: Dict[int, float] = field(default_factory=dict)
    major_mask: int = -1


@dataclass
class CoEvParsedGame:
    """One parsed Civ V Major game (duck-type compatible with ParsedGame + Wave 6 aux/scenario fields)."""

    traj: Any  # ParsedMajorTraj or TrajBatchV2
    r_win: np.ndarray
    r_shape: np.ndarray
    player_stats: List[Tuple[Optional[str], Dict[str, float]]]
    received_at: float
    true_victory: bool = False
    alive_at_end: Optional[Dict[int, bool]] = None
    max_turn: int = 0
    terminal_r_win: Optional[np.ndarray] = None
    bucket: str = "latest_coev"
    aux_horizon_targets: Optional[np.ndarray] = None  # [N, 3] float32
    aux_horizon_mask: Optional[np.ndarray] = None     # [N, 3] float32
    aux_next_delta: Optional[np.ndarray] = None       # [N, 36] float32
    aux_next_delta_mask: Optional[np.ndarray] = None  # [N] float32
    scenario_ctx: Optional[np.ndarray] = None         # [4] float32
    policy_version: int = 0
    fork_group_id: Optional[str] = None
    fork_k: int = 0
    root_id: Optional[str] = None
    save_turn: int = 0
    true_victory_rollout: bool = False
    spec_turns: int = 0

    @property
    def has_entities(self) -> bool:
        return bool(getattr(self.traj, "has_entities", False))

    @property
    def ent_snap_idx(self) -> Optional[np.ndarray]:
        return getattr(self.traj, "step_to_snap", None)

    @property
    def ent_counts(self) -> Optional[np.ndarray]:
        return getattr(self.traj, "ent_counts", None)


@dataclass
class ParsedCoEvEpisode:
    match_id: str
    bucket: str
    major_policy_id: str
    major_policy_version: int
    major_game: Optional[Any]  # CoEvParsedGame or ParsedGame
    cs_stream: Optional[ParsedRoleStream]
    barb_stream: Optional[ParsedRoleStream]
    received_at: float
    tact_stream: Optional[ParsedTacticalStream] = None
    diplo_stream: Optional[ParsedDiploStream] = None
    civics_stream: Optional[ParsedCivicsStream] = None
    econ_stream: Optional[ParsedEconStream] = None
    handicap: str = "HANDICAP_PRINCE"
    handicap_pct: int = 100
    major_mask: int = -1
    nn_won: Optional[bool] = None
    major_opp_policy_id: Optional[str] = None
    num_civs: int = 6
    sharp_opp_archetype: Optional[str] = None
    winner_player: int = -1
    fork_group_id: Optional[str] = None
    fork_k: int = 0
    root_id: Optional[str] = None
    save_turn: int = 0
    true_victory_rollout: bool = False
    spec_turns: int = 0
    eval_only: bool = False
    eval_round_id: Optional[str] = None
    eval_suite: Optional[str] = None


# ---------------------------------------------------------------------------
# Fast Vectorized Ragged `.cvtraj` Reader & Scatter Expansion Helpers
# ---------------------------------------------------------------------------
def read_cvtraj_v2_bytes_ragged(
    raw: Union[bytes, bytearray, memoryview],
    source: str = "<bytes>",
) -> ParsedMajorTraj:
    """Parse raw v2 `.cvtraj` bytes (pure `TRA2` or interleaved `ENT1`+`TRA2`) into compact ragged NumPy arrays.

    Skips allocating the ~24 MB padded `[N, 16, 24]` candidate array entirely while
    producing bit-exact fields matching `read_cvtraj_v2_bytes`.
    """
    mv = memoryview(raw)
    total = len(mv)

    rec_offs: List[int] = []
    ent_recs: List[Tuple[int, int, int, int]] = []
    step_snap_list: List[int] = []
    active_snap_by_pt: Dict[Tuple[int, int], int] = {}

    pos = 0
    hdr_size = TRAJ_HEADER_STRUCT_V2.size
    ent_hdr_size = ENT1_HEADER_STRUCT.size
    unpack_u32 = _U32_STRUCT.unpack_from
    unpack_traj = _TRAJ_SCAN_PT_STRUCT_V2.unpack_from
    unpack_ent = ENT1_HEADER_STRUCT.unpack_from
    fixed_f = _FIXED_PAYLOAD_FLOATS_V2
    stride_f = _CAND_STRIDE_FLOATS_V2
    while pos + 4 <= total:
        magic = unpack_u32(mv, pos)[0]
        if magic == CVTRAJ_MAGIC:
            if pos + hdr_size > total:
                break
            _m, turn_v, pid_v, _civ_v, hook_id, num_cands, chosen_idx = unpack_traj(mv, pos)
            if not (1 <= num_cands <= MAX_CANDS) or hook_id >= MAX_HOOKS or chosen_idx >= num_cands:
                break
            rec_bytes = hdr_size + (fixed_f + num_cands * stride_f) * 4
            if pos + rec_bytes > total:
                break
            rec_offs.append(pos)
            step_snap_list.append(active_snap_by_pt.get((pid_v, turn_v), -1))
            pos += rec_bytes
        elif magic == ENT1_MAGIC:
            if pos + ent_hdr_size > total:
                break
            _m, turn_v, pid_v, n_city, n_opp, n_unit, _flags, _snap_seq = unpack_ent(mv, pos)
            if n_city > ENT_K_CITY_MAX or n_opp > ENT_K_OPP_MAX or n_unit > ENT_K_UNIT_MAX:
                break
            rec_bytes = ent_hdr_size + (n_city * ENT_D_CITY + n_opp * ENT_D_OPP + n_unit * ENT_D_UNIT) * 4
            if pos + rec_bytes > total:
                break
            snap_id = len(ent_recs)
            ent_recs.append((pos, n_city, n_opp, n_unit))
            active_snap_by_pt[(pid_v, turn_v)] = snap_id
            pos += rec_bytes
        else:
            if pos + hdr_size > total:
                break
            raise ValueError(
                f"Corrupt v2 .cvtraj magic 0x{magic:08X} at byte {pos} in {source} "
                f"(expected 0x{CVTRAJ_MAGIC:08X} or 0x{ENT1_MAGIC:08X})"
            )

    n = len(rec_offs)
    if n == 0:
        return ParsedMajorTraj(
            turn=np.empty(0, dtype=np.int32),
            player_id=np.empty(0, dtype=np.int32),
            civ_id=np.empty(0, dtype=np.int64),
            hook_id=np.empty(0, dtype=np.int64),
            num_cands=np.empty(0, dtype=np.int32),
            chosen_idx=np.empty(0, dtype=np.int64),
            temp=np.empty(0, dtype=np.float32),
            log_prob=np.empty(0, dtype=np.float32),
            z=np.empty((0, D_Z), dtype=np.float32),
            s=np.empty((0, D_S), dtype=np.float32),
            flat_base=np.empty(0, dtype=np.float32),
            flat_cands=np.empty((0, D_C), dtype=np.float32),
            cand_offsets=np.zeros(1, dtype=np.int64),
        )

    offs_u32 = np.asarray(rec_offs, dtype=np.int64) >> 2
    n_u32 = total >> 2
    u32_view = np.frombuffer(mv, dtype="<u4", count=n_u32)
    f32_view = np.frombuffer(mv, dtype="<f4", count=n_u32)

    w1 = u32_view[offs_u32 + 1]
    w2 = u32_view[offs_u32 + 2]
    turn_arr = (w1 & 0xFFFF).astype(np.int32)
    player_arr = ((w1 >> 16) & 0xFF).astype(np.int32)
    civ_arr = np.minimum((w1 >> 24) & 0xFF, NUM_CIVS - 1).astype(np.int64)
    hook_arr = (w2 & 0xFF).astype(np.int64)
    ncands_arr = ((w2 >> 8) & 0xFF).astype(np.int32)
    chosen_arr = ((w2 >> 16) & 0xFF).astype(np.int64)
    temp_arr = f32_view[offs_u32 + 3].astype(np.float32, copy=True)
    logp_arr = f32_view[offs_u32 + 4].astype(np.float32, copy=True)

    cand_offsets = np.empty(n + 1, dtype=np.int64)
    cand_offsets[0] = 0
    np.cumsum(ncands_arr, dtype=np.int64, out=cand_offsets[1:])
    total_k = int(cand_offsets[-1])

    z_arr = np.empty((n, D_Z), dtype=np.float32)
    s_arr = np.empty((n, D_S), dtype=np.float32)
    flat_base = np.empty(total_k, dtype=np.float32)
    flat_cands = np.empty((total_k, D_C), dtype=np.float32)

    p0 = D_Z
    p1 = p0 + D_M
    p2 = p1 + D_S
    pay_u32 = offs_u32 + 5

    for nc in range(1, MAX_CANDS + 1):
        rows = np.flatnonzero(ncands_arr == nc)
        if rows.size == 0:
            continue
        n_floats = fixed_f + nc * stride_f
        p3 = p2 + nc
        idx_rel = np.arange(n_floats, dtype=np.int64)
        k_rel = np.arange(nc, dtype=np.int64)
        for st in range(0, rows.size, 1024):
            r_sl = rows[st : st + 1024]
            block = f32_view[pay_u32[r_sl, None] + idx_rel[None, :]]
            z_arr[r_sl] = block[:, :p0]
            s_arr[r_sl] = block[:, p1:p2]
            dst_k = (cand_offsets[r_sl, None] + k_rel[None, :]).reshape(-1)
            flat_base[dst_k] = block[:, p2:p3].reshape(-1)
            flat_cands[dst_k] = block[:, p3:].reshape(-1, D_C)

    if ent_recs:
        (
            step_to_snap,
            ent_city_offsets,
            ent_opp_offsets,
            ent_unit_offsets,
            ent_cities_flat,
            ent_opps_flat,
            ent_units_flat,
        ) = _extract_ent1_tables(mv, ent_recs, step_snap_list)
    else:
        step_to_snap = None
        ent_city_offsets = None
        ent_opp_offsets = None
        ent_unit_offsets = None
        ent_cities_flat = None
        ent_opps_flat = None
        ent_units_flat = None

    return ParsedMajorTraj(
        turn=turn_arr,
        player_id=player_arr,
        civ_id=civ_arr,
        hook_id=hook_arr,
        num_cands=ncands_arr,
        chosen_idx=chosen_arr,
        temp=temp_arr,
        log_prob=logp_arr,
        z=z_arr,
        s=s_arr,
        flat_base=flat_base,
        flat_cands=flat_cands,
        cand_offsets=cand_offsets,
        step_to_snap=step_to_snap,
        ent_city_offsets=ent_city_offsets,
        ent_opp_offsets=ent_opp_offsets,
        ent_unit_offsets=ent_unit_offsets,
        ent_cities_flat=ent_cities_flat,
        ent_opps_flat=ent_opps_flat,
        ent_units_flat=ent_units_flat,
    )


def expand_entities_into(
    traj: Any,
    snap_ids: np.ndarray,
    out_city: np.ndarray,
    out_opp: np.ndarray,
    out_unit: np.ndarray,
    out_counts: np.ndarray,
) -> None:
    """Vectorized scatter of selected entity snapshots `snap_ids` into pre-zeroed padded outputs.

    `out_city` ([m, 12, 16]), `out_opp` ([m, 5, 16]), and `out_unit` ([m, 16, 12]) must be
    pre-zeroed by the caller so padded slots remain exact 0.0.
    """
    m = int(snap_ids.shape[0])
    if m == 0:
        return
    assert (
        traj.ent_city_offsets is not None
        and traj.ent_opp_offsets is not None
        and traj.ent_unit_offsets is not None
        and traj.ent_cities_flat is not None
        and traj.ent_opps_flat is not None
        and traj.ent_units_flat is not None
    )

    def _scatter(offsets: np.ndarray, flat: np.ndarray, out_buf: np.ndarray) -> np.ndarray:
        starts = offsets[snap_ids]
        counts = (offsets[snap_ids + 1] - starts).astype(np.int64, copy=False)
        total_e = int(counts.sum())
        if total_e > 0:
            row_ids = np.repeat(np.arange(m, dtype=np.int64), counts)
            ends_out = np.cumsum(counts, dtype=np.int64)
            starts_out = ends_out - counts
            col_ids = np.arange(total_e, dtype=np.int64) - np.repeat(starts_out, counts)
            src_idx = np.repeat(starts, counts) + col_ids
            out_buf[row_ids, col_ids] = flat[src_idx]
        return counts

    out_counts[:, 0] = _scatter(traj.ent_city_offsets, traj.ent_cities_flat, out_city)
    out_counts[:, 1] = _scatter(traj.ent_opp_offsets, traj.ent_opps_flat, out_opp)
    out_counts[:, 2] = _scatter(traj.ent_unit_offsets, traj.ent_units_flat, out_unit)


def materialize_entities_padded(
    traj: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand all unique snapshots of `traj` into padded `(ent_city, ent_opp, ent_unit, ent_counts)`."""
    n_snap = int(getattr(traj, "num_entity_snaps", 0))
    out_city = np.zeros((n_snap, ENT_K_CITY_MAX, ENT_D_CITY), dtype=np.float32)
    out_opp = np.zeros((n_snap, ENT_K_OPP_MAX, ENT_D_OPP), dtype=np.float32)
    out_unit = np.zeros((n_snap, ENT_K_UNIT_MAX, ENT_D_UNIT), dtype=np.float32)
    out_counts = np.zeros((n_snap, 3), dtype=np.int32)
    if n_snap > 0:
        expand_entities_into(
            traj,
            np.arange(n_snap, dtype=np.int64),
            out_city,
            out_opp,
            out_unit,
            out_counts,
        )
    return out_city, out_opp, out_unit, out_counts


def expand_ragged_into(
    traj: ParsedMajorTraj,
    sl: np.ndarray,
    out_base: np.ndarray,
    out_cands: np.ndarray,
    out_mask: np.ndarray,
) -> None:
    """Vectorized scatter of kept rows `sl` from ragged `traj` into pre-zeroed padded outputs.

    `out_base` ([m, MAX_CANDS] float32) and `out_cands` ([m, MAX_CANDS, D_C] float32) must be
    pre-zeroed by the caller so padded tail positions stay exact 0.0.
    """
    m = int(sl.shape[0])
    if m == 0:
        return
    nc = traj.num_cands[sl]
    out_mask[:] = _CAND_MASK_LUT_V2[nc]
    total_k = int(nc.sum())
    if total_k == 0:
        return
    assert traj.cand_offsets is not None and traj.flat_base is not None and traj.flat_cands is not None
    starts = traj.cand_offsets[sl]
    row_ids = np.repeat(np.arange(m, dtype=np.int64), nc)
    ends_out = np.cumsum(nc, dtype=np.int64)
    starts_out = ends_out - nc
    col_ids = np.arange(total_k, dtype=np.int64) - np.repeat(starts_out, nc)
    src_idx = np.repeat(starts, nc) + col_ids
    out_base[row_ids, col_ids] = traj.flat_base[src_idx]
    out_cands[row_ids, col_ids] = traj.flat_cands[src_idx]


def expand_ragged_base_and_mask(
    traj: ParsedMajorTraj,
    sl: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Expand ONLY `(base_scores, cand_mask)` for selected rows `sl` (used by H4 no-op filter)."""
    m = int(sl.shape[0])
    out_base = np.zeros((m, MAX_CANDS), dtype=np.float32)
    out_mask = np.zeros((m, MAX_CANDS), dtype=bool)
    if m == 0:
        return out_base, out_mask
    nc = traj.num_cands[sl]
    out_mask[:] = _CAND_MASK_LUT_V2[nc]
    total_k = int(nc.sum())
    if total_k == 0:
        return out_base, out_mask
    assert traj.cand_offsets is not None and traj.flat_base is not None
    starts = traj.cand_offsets[sl]
    row_ids = np.repeat(np.arange(m, dtype=np.int64), nc)
    ends_out = np.cumsum(nc, dtype=np.int64)
    starts_out = ends_out - nc
    col_ids = np.arange(total_k, dtype=np.int64) - np.repeat(starts_out, nc)
    src_idx = np.repeat(starts, nc) + col_ids
    out_base[row_ids, col_ids] = traj.flat_base[src_idx]
    return out_base, out_mask


# ---------------------------------------------------------------------------
# Pure-NumPy Helpers (Scenario Ctx, ASI Stats, CS Survival, Fast Minor Count)
# ---------------------------------------------------------------------------
_HANDICAP_STRENGTH_KNOTS: Dict[str, Tuple[float, float, float]] = {
    # handicap -> (val_at_0pct, val_at_50pct, val_at_100pct)
    "HANDICAP_SETTLER": (0.0, 0.0, 0.0),
    "HANDICAP_CHIEFTAIN": (0.0, 0.0, 0.0),
    "HANDICAP_WARLORD": (0.0, 0.0, 0.0),
    "HANDICAP_PRINCE": (0.0, 0.0, 0.0),
    "HANDICAP_KING": (0.0, 0.15, 0.30),
    "HANDICAP_EMPEROR": (0.30, 0.40, 0.50),
    "HANDICAP_IMMORTAL": (0.50, 0.62, 0.75),
    "HANDICAP_DEITY": (0.75, 0.87, 1.00),
}


def _handicap_to_strength(handicap: str, handicap_pct: int = 100) -> float:
    """Map (opp_handicap, handicap_pct) to continuous handicap_strength in [0.0, 1.0]."""
    h = str(handicap or "HANDICAP_PRINCE").strip().upper()
    if not h.startswith("HANDICAP_"):
        h = f"HANDICAP_{h}"
    v0, v50, v100 = _HANDICAP_STRENGTH_KNOTS.get(h, (0.0, 0.0, 0.0))
    pct = max(0.0, min(100.0, float(handicap_pct)))
    if pct <= 50.0:
        val = v0 + (v50 - v0) * (pct / 50.0)
    else:
        val = v50 + (v100 - v50) * ((pct - 50.0) / 50.0)
    return float(max(0.0, min(1.0, val)))


def build_scenario_ctx(
    bucket: str,
    era: str = "",
    max_turns: int = 150,
    handicap: str = "HANDICAP_PRINCE",
    handicap_pct: int = 100,
) -> np.ndarray:
    """Build training-only 4-float critic context: [is_boss_raid, is_3v3_hard, handicap_strength, max_turns_norm]."""
    del era  # Wave 8+: slot 2 carries continuous handicap_strength matching coev_learner_server._build_scenario_ctx
    h_str = _handicap_to_strength(handicap, handicap_pct)
    turns_norm = min(max(float(max_turns) / 300.0, 0.0), 1.5)
    return np.array(
        [
            1.0 if bucket == "boss_raid" else 0.0,
            1.0 if bucket == "hard_scenario" else 0.0,
            h_str,
            turns_norm,
        ],
        dtype=np.float32,
    )


def count_packed_traj_records(
    data: Union[bytes, bytearray, memoryview],
    expected_magic: int,
    max_cands: int,
    fixed_floats: int,
    cand_stride_floats: int,
    expected_role: Optional[int] = None,
    alt_magic_extra_floats: Optional[Dict[int, int]] = None,
) -> int:
    """Fast header-only record counter for 20B-header MTR1/TTR1/TTR2/DTR1/DTR2/CFR1/ETR1 streams."""
    mv = memoryview(data)
    total = len(mv)
    off = 0
    count = 0
    if expected_role is None:
        v2_magic = -1
        v2_extra = 0
        if alt_magic_extra_floats is None:
            if expected_magic == TTR1_MAGIC:
                v2_magic = TTR2_MAGIC
                v2_extra = _D_STRAT
            elif expected_magic == DTR1_MAGIC:
                v2_magic = DTR2_MAGIC
                v2_extra = _D_STRAT
        unpack = _TRAJ_MAGIC_NC_STRUCT.unpack_from
        while off + 20 <= total:
            magic, num_cands = unpack(mv, off)
            if magic == expected_magic:
                extra_f = 0
            elif v2_magic >= 0 and magic == v2_magic:
                extra_f = v2_extra
            elif alt_magic_extra_floats is not None and magic in alt_magic_extra_floats:
                extra_f = int(alt_magic_extra_floats[magic])
            else:
                raise ValueError(f"Bad traj magic at offset {off}: 0x{magic:08X}")
            if num_cands <= 0 or num_cands > max_cands:
                raise ValueError(f"Invalid num_cands={num_cands} at offset {off}")
            rec_bytes = 20 + (fixed_floats + extra_f + num_cands * cand_stride_floats) * 4
            if off + rec_bytes > total:
                break
            off += rec_bytes
            count += 1
    else:
        unpack_r = _MTR1_MAGIC_ROLE_NC_STRUCT.unpack_from
        while off + 20 <= total:
            magic, role_v, num_cands = unpack_r(mv, off)
            if magic != expected_magic:
                raise ValueError(f"Bad traj magic at offset {off}: 0x{magic:08X}")
            if num_cands <= 0 or num_cands > max_cands:
                raise ValueError(f"Invalid num_cands={num_cands} at offset {off}")
            rec_bytes = 20 + (fixed_floats + num_cands * cand_stride_floats) * 4
            if off + rec_bytes > total:
                break
            off += rec_bytes
            if role_v == expected_role:
                count += 1
    return count


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _nearest_archetype_10d(z_vec: np.ndarray) -> Optional[str]:
    z = np.asarray(z_vec, dtype=np.float32).reshape(D_Z)
    s = float(z.sum())
    if s > 1e-6:
        z = z / s
    dists = np.abs(_ARCH10_MAT - z[None, :]).sum(axis=1)
    if float(dists.min()) > 0.35:
        return None
    return _ARCH10_NAMES[int(np.argmin(dists))]


def _parse_job_archetypes_raw(raw_text: str) -> Dict[int, str]:
    try:
        job = json.loads(raw_text)
    except Exception:
        return {}
    env = job.get("env") or {}
    out: Dict[int, str] = {}
    for k, v in env.items():
        if k.startswith("CIV5_NN_Z_") and k[len("CIV5_NN_Z_") :].isdigit():
            pid = int(k[len("CIV5_NN_Z_") :])
            parts = [_safe_float(x) for x in str(v).split(",")]
            if len(parts) == D_Z:
                arch = _nearest_archetype_10d(np.array(parts, dtype=np.float32))
                if arch is not None:
                    out[pid] = arch
    if out:
        return out
    combined = env.get("CIV5_NN_Z", "")
    if combined:
        for chunk in str(combined).split(";"):
            chunk = chunk.strip()
            if ":" not in chunk:
                continue
            pid_s, vec_s = chunk.split(":", 1)
            if not pid_s.strip().isdigit():
                continue
            parts = [_safe_float(x) for x in vec_s.split(",")]
            if len(parts) == D_Z:
                arch = _nearest_archetype_10d(np.array(parts, dtype=np.float32))
                if arch is not None:
                    out[int(pid_s.strip())] = arch
    return out


@contextlib.contextmanager
def _open_csv_src(src: Any):
    if isinstance(src, (bytes, bytearray, memoryview)):
        yield io.StringIO(bytes(src).decode("utf-8", errors="replace"))
    elif isinstance(src, io.BytesIO):
        yield io.StringIO(src.getvalue().decode("utf-8", errors="replace"))
    elif isinstance(src, io.StringIO):
        src.seek(0)
        yield src
    else:
        with open(src, "r", newline="", encoding="utf-8") as f:
            yield f


def extract_game_asi_stats_pure(
    summary_src: Any,
    wars_src: Any = None,
    events_src: Any = None,
    target_turn: Optional[int] = None,
    major_mask: int = -1,
    job_bytes: Optional[bytes] = None,
) -> List[Tuple[Optional[str], Dict[str, float]]]:
    """Pure-NumPy mirror of `civ_ai.civ5.training.impala_utils._extract_game_asi_stats`."""
    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    try:
        with _open_csv_src(summary_src) as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"))
                rows_by_turn.setdefault(t, []).append(row)
    except Exception:
        return []
    if not rows_by_turn:
        return []

    max_turn = max(rows_by_turn.keys())
    eff_target = min(max_turn, int(target_turn)) if target_turn is not None else max_turn
    turns_le = [t for t in rows_by_turn if t <= eff_target]
    snap_turn = max(turns_le) if turns_le else max_turn
    snap_rows = rows_by_turn[snap_turn]

    civ_war_partners: Dict[int, set] = {}
    if wars_src is not None and (
        isinstance(wars_src, (bytes, bytearray, memoryview, io.BytesIO, io.StringIO))
        or Path(wars_src).exists()
    ):
        try:
            with _open_csv_src(wars_src) as f:
                for row in csv.DictReader(f):
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if pa >= 0 and pb >= 0 and pa != pb:
                        civ_war_partners.setdefault(pa, set()).add(pb)
                        civ_war_partners.setdefault(pb, set()).add(pa)
        except Exception:
            pass

    civ_caps: Dict[int, int] = {}
    if events_src is not None and (
        isinstance(events_src, (bytes, bytearray, memoryview, io.BytesIO, io.StringIO))
        or Path(events_src).exists()
    ):
        try:
            with _open_csv_src(events_src) as f:
                for row in csv.DictReader(f):
                    if (row.get("type") or "").strip().lower() == "capture":
                        pa = _safe_int(row.get("a"), -1)
                        if pa >= 0:
                            civ_caps[pa] = civ_caps.get(pa, 0) + 1
        except Exception:
            pass

    p_arch = (
        _parse_job_archetypes_raw(job_bytes.decode("utf-8", errors="replace"))
        if job_bytes is not None
        else {}
    )
    raw_by_pid: List[Tuple[int, Dict[str, float]]] = []
    for r in snap_rows:
        pid = _safe_int(r.get("player"), -1)
        if pid < 0:
            continue
        c_cities = _safe_float(r.get("cities"))
        c_pop = _safe_float(r.get("population"))
        vals = {
            "cities": c_cities,
            "sci": _safe_float(r.get("science")),
            "pop": c_pop,
            "mil": _safe_float(r.get("military_might")),
            "naval": _safe_float(r.get("rec_naval_units")),
            "techs": _safe_float(r.get("techs")),
            "wars": float(len(civ_war_partners.get(pid, set()))),
            "gold": _safe_float(r.get("gold_per_turn")) + 0.1 * _safe_float(r.get("gold")),
            "wonders": _safe_float(r.get("wonders")),
            "policies": _safe_float(r.get("policies")),
            "tall": c_pop / max(c_cities, 1.0),
            "faith": _safe_float(r.get("faith")) + 5.0 * _safe_float(r.get("faith_per_turn")),
            "cs": 2.0 * _safe_float(r.get("cs_allies")) + _safe_float(r.get("cs_friends")),
            "caps": float(civ_caps.get(pid, 0)),
        }
        raw_by_pid.append((pid, vals))

    if not raw_by_pid:
        return []

    game_means: Dict[str, float] = {
        k: float(np.mean([v[k] for _, v in raw_by_pid]))
        for k in _ASI_METRIC_KEYS
    }

    stats: List[Tuple[Optional[str], Dict[str, float]]] = []
    for pid, vals in raw_by_pid:
        if major_mask >= 0 and not ((major_mask >> pid) & 1):
            continue
        norm_vals: Dict[str, float] = {}
        for k, v in vals.items():
            gm = game_means[k]
            if gm > 1e-6:
                norm_vals[k] = float(v / max(gm, 1e-6) - 1.0)
        stats.append((p_arch.get(pid), norm_vals))
    return stats


def parse_cs_survival_from_csvs_pure(
    summary_src: Optional[Any],
    events_src: Optional[Any] = None,
) -> Tuple[Dict[int, bool], int]:
    """Pure-Python mirror of `civ_ai.civ5.models.minors_coev.parse_cs_survival_from_csvs`."""
    alive_at_end: Dict[int, bool] = {}
    max_turn = 0

    def _has_src(src: Any) -> bool:
        if src is None:
            return False
        if isinstance(src, (bytes, bytearray, memoryview)):
            return len(src) > 0
        return Path(src).exists()

    summary_pids: set = set()
    if _has_src(summary_src):
        rows_by_turn: Dict[int, List[Dict[str, str]]] = defaultdict(list)
        with _open_csv_src(summary_src) as f:
            for row in csv.DictReader(f):
                try:
                    t = int(float(row.get("turn") or 0))
                except ValueError:
                    continue
                if t > max_turn:
                    max_turn = t
                rows_by_turn[t].append(row)
        for row in rows_by_turn.get(max_turn, []):
            try:
                pid = int(float(row.get("player") or -1))
                alive_v = float(row.get("alive") or 0.0)
                cities_v = float(row.get("cities") or 1.0)
            except ValueError:
                continue
            if pid >= 0:
                alive_at_end[pid] = (alive_v > 0.5) and (cities_v > 0.0)
                summary_pids.add(pid)

    if _has_src(events_src):
        with _open_csv_src(events_src) as f:
            for row in csv.DictReader(f):
                etype = (row.get("type") or "").strip().lower()
                try:
                    pb = int(float(row.get("b") or -1))
                except ValueError:
                    pb = -1
                if pb < 0 or pb in summary_pids:
                    continue
                if etype == "capture":
                    alive_at_end[pb] = False
                elif etype in ("liberate", "liberated"):
                    alive_at_end[pb] = True

    return alive_at_end, max_turn


# ---------------------------------------------------------------------------
# COEV1BIN Pack (Actor VM) & Zero-Copy Unpack (Learner HTTP Handler)
# ---------------------------------------------------------------------------
def _read_first_existing(gdir: Path, names: Sequence[str]) -> Optional[bytes]:
    for name in names:
        p = gdir / name
        if p.exists() and p.is_file():
            data = p.read_bytes()
            if data:
                return data
    return None


def _align8(n: int) -> int:
    return (n + 7) & ~7


def pack_episode_coev1(
    gdir: Union[str, Path],
    match_spec: Optional[Dict[str, Any]] = None,
    *,
    major_gamma: Optional[float] = None,
    major_gamma_shape: Optional[float] = None,
    minor_gamma: Optional[float] = None,
    compute_aux: Optional[bool] = None,
    parse_cs_barb: Optional[bool] = None,
    parse_tact_diplo: Optional[bool] = None,
    parse_civics: Optional[bool] = None,
    parse_econ: Optional[bool] = None,
    v_true_weights: Optional[Any] = None,
) -> Optional[bytes]:
    """Actor-side pre-parser: reads `/dev/shm/ep_*` files and packs compact ragged `COEV1BIN` bytes."""
    gpath = Path(gdir)
    spec: Dict[str, Any] = dict(match_spec) if match_spec is not None else {}
    if not spec:
        spec_path = gpath / "match_spec.json"
        if spec_path.exists():
            try:
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
            except Exception:
                spec = {}

    eff_major_gamma = float(
        major_gamma if major_gamma is not None else spec.get("major_gamma", 0.9990)
    )
    eff_major_gamma_shape = float(
        major_gamma_shape if major_gamma_shape is not None else spec.get("major_gamma_shape", 0.992)
    )
    eff_minor_gamma = float(
        minor_gamma if minor_gamma is not None else spec.get("minor_gamma", 0.97)
    )
    eff_compute_aux = bool(
        compute_aux if compute_aux is not None else spec.get("compute_aux", True)
    )
    freeze_minors = bool(spec.get("freeze_minors", False))
    freeze_cs_barb = freeze_minors or bool(spec.get("freeze_cs_barb", False))
    eff_cs_barb = (not freeze_cs_barb) if parse_cs_barb is None else bool(parse_cs_barb)
    eff_tact_diplo = (not freeze_minors) if parse_tact_diplo is None else bool(parse_tact_diplo)
    eff_civics = (not freeze_minors) if parse_civics is None else bool(parse_civics)
    eff_econ = (not freeze_minors) if parse_econ is None else bool(parse_econ)

    now = time.time()
    match_id = str(spec.get("match_id") or f"ep_{int(now * 1000)}")
    bucket = str(spec.get("bucket") or "latest_coev")
    handicap = str(spec.get("opponent_handicap") or spec.get("handicap") or "HANDICAP_PRINCE").strip().upper()
    if not handicap.startswith("HANDICAP_"):
        handicap = f"HANDICAP_{handicap}"
    handicap_pct = int(
        spec.get("opponent_handicap_pct")
        if spec.get("opponent_handicap_pct") is not None
        else spec.get("handicap_pct", 100)
    )
    start_era = str(spec.get("start_era") or spec.get("era") or "")
    num_civs = int(spec.get("players") or spec.get("num_civs") or 6)
    sharp_opp_arch = str(spec.get("sharp_opp_archetype")) if spec.get("sharp_opp_archetype") else None
    fork_group_id = str(spec["fork_group_id"]) if spec.get("fork_group_id") else None
    fork_k = int(spec.get("fork_k") or 0)
    root_id = str(spec["root_id"]) if spec.get("root_id") else None
    save_turn = int(spec.get("save_turn") or 0)
    true_victory_rollout = bool(spec.get("true_victory_rollout", False))
    spec_turns_val = int(spec.get("turns") or 0)
    eval_only = bool(spec.get("eval_only", False))
    eval_round_id = str(spec["eval_round_id"]) if spec.get("eval_round_id") else None
    eval_suite = str(spec["eval_suite"]) if spec.get("eval_suite") else None

    major_spec = spec.get("major_policy") or {}
    major_opp_spec = spec.get("major_opp_policy") or {}
    cs_spec = spec.get("cs_policy") or {}
    barb_spec = spec.get("barb_policy") or {}
    tact_spec = spec.get("tact_policy") or {}
    diplo_spec = spec.get("diplo_policy") or {}
    civics_spec = spec.get("civics_policy") or {}
    econ_spec = spec.get("econ_policy") or {}

    major_pid = str(major_spec.get("id") or "major_v0")
    major_ver = int(major_spec.get("version", 0))
    major_mask = int(major_spec.get("mask", -1))
    major_opp_pid = str(major_opp_spec.get("id")) if major_opp_spec.get("id") else None
    cs_pid = str(cs_spec.get("id") or "cs_v0")
    cs_ver = int(cs_spec.get("version", 0))
    barb_pid = str(barb_spec.get("id") or "barb_v0")
    barb_ver = int(barb_spec.get("version", 0))
    tact_pid = str(tact_spec.get("id") or "tact_v0")
    tact_ver = int(tact_spec.get("version", -1))
    diplo_pid = str(diplo_spec.get("id") or "diplo_v0")
    diplo_ver = int(diplo_spec.get("version", -1))
    civics_pid = str(civics_spec.get("id") or "civics_v0")
    civics_ver = int(civics_spec.get("version", -1))
    econ_pid = str(econ_spec.get("id") or spec.get("econ_id") or "econ_v0")
    econ_ver = int(econ_spec.get("version", -1))

    summary_bytes = _read_first_existing(gpath, ("summary.csv",))
    wars_bytes = _read_first_existing(gpath, ("wars.csv",))
    events_bytes = _read_first_existing(gpath, ("events.csv",))
    stdout_bytes = _read_first_existing(gpath, ("stdout.txt",))
    job_bytes = _read_first_existing(gpath, ("job.json",))
    traj_bytes = _read_first_existing(gpath, ("traj_v2.cvtraj", "traj.cvtraj"))

    is_asym = (bucket in ("hard_scenario", "boss_raid")) or (
        bucket == "save_fork_grpo"
        and handicap != "HANDICAP_PRINCE"
        and handicap_pct > 0
    )
    outcomes = None
    eff_r_win_map: Dict[int, float] = {}
    player_r_win: Dict[int, float] = {}
    cities_captured: Dict[int, int] = {}
    cities_lost: Dict[int, int] = {}
    nn_won: Optional[bool] = None
    winner_player = -1
    if summary_bytes:
        try:
            outcomes = parse_game_outcomes_v2(
                summary_bytes,
                wars_csv=wars_bytes,
                events_csv=events_bytes,
                stdout_txt=stdout_bytes,
            )
            victory_focus_g = bool(spec.get("victory_focus", False))
            eff_r_win_map = compute_effective_terminal_r_win(
                outcomes,
                is_asymmetric=is_asym,
                v_true_weights=v_true_weights,
                summary_csv=summary_bytes,
                wars_csv=wars_bytes,
                events_csv=events_bytes,
                victory_focus=victory_focus_g,
            )
            player_r_win = {int(k): float(v) for k, v in eff_r_win_map.items()}
            cities_captured = {int(k): int(v) for k, v in outcomes.cities_captured.items()}
            cities_lost = {int(k): int(v) for k, v in outcomes.cities_lost.items()}
            winner_player = int(outcomes.winner_player)
            if v_true_weights is not None and (not outcomes.true_victory) and eff_r_win_map:
                alive_ps = [p for p in outcomes.players if outcomes.alive_at_end.get(p, True)]
                if alive_ps:
                    winner_player = int(max(alive_ps, key=lambda p: eff_r_win_map.get(p, -1e9)))
            if winner_player >= 0:
                if major_mask > 0:
                    nn_won = bool((major_mask >> int(winner_player)) & 1)
                else:
                    nn_won = True
        except Exception:
            outcomes = None

    # Payload chunks builder (8-byte aligned!)
    payload_parts: List[Any] = []
    payload_off = 0
    array_specs: List[List[Any]] = []
    minor_specs: Dict[str, Dict[str, Any]] = {}

    def _append_array(name: str, arr: np.ndarray, dtype_str: str) -> None:
        nonlocal payload_off
        c_arr = np.ascontiguousarray(arr, dtype=dtype_str)
        nb = int(c_arr.nbytes)
        array_specs.append([name, dtype_str, [int(d) for d in c_arr.shape], payload_off, nb])
        if nb > 0:
            payload_parts.append(memoryview(c_arr).cast("B"))
            pad = (-nb) & 7
            if pad:
                payload_parts.append(_PAD_ZEROS[pad])
            payload_off += nb + pad

    def _append_blob(raw_blob: bytes) -> Tuple[int, int]:
        nonlocal payload_off
        off = payload_off
        nb = len(raw_blob)
        if nb > 0:
            payload_parts.append(raw_blob)
            pad = (-nb) & 7
            if pad:
                payload_parts.append(_PAD_ZEROS[pad])
            payload_off += nb + pad
        return off, nb

    # 1. Major trajectory (ragged!) + returns + ASI + optional aux targets + optional v4 ENT1 entities
    has_major = False
    has_aux = False
    has_entities = False
    num_entity_snaps = 0
    major_num_steps = 0
    major_total_cands = 0
    true_victory = bool(outcomes.true_victory) if outcomes is not None else False
    max_turn = int(outcomes.max_turn) if outcomes is not None else 0
    alive_at_end: Dict[int, bool] = (
        {int(k): bool(v) for k, v in outcomes.alive_at_end.items()} if outcomes is not None else {}
    )
    player_stats: List[Tuple[Optional[str], Dict[str, float]]] = []

    if traj_bytes is not None and outcomes is not None:
        traj = read_cvtraj_v2_bytes_ragged(traj_bytes, source=f"{match_id}/traj_v2.cvtraj")
        if len(traj) > 0:
            has_major = True
            major_num_steps = len(traj)
            assert traj.flat_base is not None and traj.flat_cands is not None and traj.cand_offsets is not None
            major_total_cands = int(traj.flat_base.shape[0])
            r_win, r_shape = compute_decomposed_returns_v2(
                traj,  # type: ignore[arg-type]
                outcomes,
                gamma=eff_major_gamma,
                gamma_win=eff_major_gamma,
                gamma_shape=eff_major_gamma_shape,
                is_asymmetric=is_asym,
                v_true_weights=v_true_weights,
                summary_csv=summary_bytes,
                wars_csv=wars_bytes,
                events_csv=events_bytes,
                victory_focus=bool(spec.get("victory_focus", False)),
            )
            term_r_win = np.array(
                [
                    float(eff_r_win_map.get(int(pid), outcomes.terminal_r_win.get(int(pid), 0.0)))
                    for pid in traj.player_id
                ],
                dtype=np.float32,
            )
            spec_turns = int(spec.get("turns") or outcomes.max_turn or 150)
            player_stats = extract_game_asi_stats_pure(
                summary_bytes,
                wars_bytes,
                events_bytes,
                target_turn=min(outcomes.max_turn, spec_turns),
                major_mask=major_mask,
                job_bytes=job_bytes,
            )
            true_victory = bool(outcomes.true_victory)
            max_turn = int(outcomes.max_turn)
            alive_at_end = {int(k): bool(v) for k, v in outcomes.alive_at_end.items()}
            scen_ctx = build_scenario_ctx(
                bucket, start_era, spec_turns, handicap=handicap, handicap_pct=handicap_pct
            )

            _append_array("turn", traj.turn, "<i4")
            _append_array("player_id", traj.player_id, "<i4")
            _append_array("civ_id", traj.civ_id, "<i8")
            _append_array("hook_id", traj.hook_id, "<i8")
            _append_array("num_cands", traj.num_cands, "<i4")
            _append_array("chosen_idx", traj.chosen_idx, "<i8")
            _append_array("temp", traj.temp, "<f4")
            _append_array("log_prob", traj.log_prob, "<f4")
            _append_array("z", traj.z, "<f4")
            _append_array("s", traj.s, "<f4")
            _append_array("flat_base", traj.flat_base, "<f4")
            _append_array("flat_cands", traj.flat_cands, "<f4")
            _append_array("cand_offsets", traj.cand_offsets, "<i8")
            _append_array("r_win", r_win, "<f4")
            _append_array("r_shape", r_shape, "<f4")
            _append_array("terminal_r_win", term_r_win, "<f4")
            _append_array("scenario_ctx", scen_ctx, "<f4")

            if eff_compute_aux:
                aux_h_t, aux_h_m, aux_d_t, aux_d_m = compute_aux_targets_v3(
                    traj, outcomes  # type: ignore[arg-type]
                )
                has_aux = True
                _append_array("aux_horizon_targets", aux_h_t, "<f4")
                _append_array("aux_horizon_mask", aux_h_m, "<f4")
                _append_array("aux_next_delta", aux_d_t, "<f4")
                _append_array("aux_next_delta_mask", aux_d_m, "<f4")

            if traj.has_entities:
                assert (
                    traj.step_to_snap is not None
                    and traj.ent_city_offsets is not None
                    and traj.ent_opp_offsets is not None
                    and traj.ent_unit_offsets is not None
                    and traj.ent_cities_flat is not None
                    and traj.ent_opps_flat is not None
                    and traj.ent_units_flat is not None
                )
                has_entities = True
                num_entity_snaps = traj.num_entity_snaps
                _append_array("step_to_snap", traj.step_to_snap, "<i4")
                _append_array("ent_city_offsets", traj.ent_city_offsets, "<i8")
                _append_array("ent_opp_offsets", traj.ent_opp_offsets, "<i8")
                _append_array("ent_unit_offsets", traj.ent_unit_offsets, "<i8")
                _append_array("ent_cities_flat", traj.ent_cities_flat, "<f4")
                _append_array("ent_opps_flat", traj.ent_opps_flat, "<f4")
                _append_array("ent_units_flat", traj.ent_units_flat, "<f4")

    # 2. Minor streams (raw byte slices + fast header-only record counts!)
    cs_alive_at_end: Dict[int, bool] = {}
    cs_max_game_turn = 0
    if eff_cs_barb:
        cs_bytes = _read_first_existing(gpath, ("traj_cs.mtr1",))
        if cs_bytes:
            try:
                cs_cnt = count_packed_traj_records(
                    cs_bytes,
                    expected_magic=MTR1_MAGIC,
                    max_cands=_MTR1_MAX_CANDS,
                    fixed_floats=_MTR1_FIXED_FLOATS,
                    cand_stride_floats=_MTR1_CAND_STRIDE,
                    expected_role=ROLE_CITY_STATE,
                )
                if cs_cnt > 0:
                    cs_alive_at_end, cs_max_game_turn = parse_cs_survival_from_csvs_pure(
                        summary_bytes, events_bytes
                    )
                    off, nb = _append_blob(cs_bytes)
                    minor_specs["cs"] = {
                        "policy_id": cs_pid,
                        "policy_version": cs_ver,
                        "num_records": cs_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

        barb_bytes = _read_first_existing(gpath, ("traj_barb.mtr1",))
        if barb_bytes:
            try:
                barb_cnt = count_packed_traj_records(
                    barb_bytes,
                    expected_magic=MTR1_MAGIC,
                    max_cands=_MTR1_MAX_CANDS,
                    fixed_floats=_MTR1_FIXED_FLOATS,
                    cand_stride_floats=_MTR1_CAND_STRIDE,
                    expected_role=ROLE_BARBARIAN,
                )
                if barb_cnt > 0:
                    off, nb = _append_blob(barb_bytes)
                    minor_specs["barb"] = {
                        "policy_id": barb_pid,
                        "policy_version": barb_ver,
                        "num_records": barb_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

    if eff_tact_diplo:
        tact_bytes = _read_first_existing(gpath, ("traj_tact.ttraj", "tact.ttraj"))
        if tact_bytes:
            try:
                tact_cnt = count_packed_traj_records(
                    tact_bytes,
                    expected_magic=TTR1_MAGIC,
                    max_cands=_TTR1_MAX_CANDS,
                    fixed_floats=_TTR1_FIXED_FLOATS,
                    cand_stride_floats=_TTR1_CAND_STRIDE,
                )
                if tact_cnt > 0:
                    off, nb = _append_blob(tact_bytes)
                    minor_specs["tact"] = {
                        "policy_id": tact_pid,
                        "policy_version": tact_ver,
                        "num_records": tact_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

        diplo_bytes = _read_first_existing(gpath, ("traj_diplo.dtraj", "diplo.dtraj"))
        if diplo_bytes:
            try:
                diplo_cnt = count_packed_traj_records(
                    diplo_bytes,
                    expected_magic=DTR1_MAGIC,
                    max_cands=_DTR1_MAX_CANDS,
                    fixed_floats=_DTR1_FIXED_FLOATS,
                    cand_stride_floats=_DTR1_CAND_STRIDE,
                )
                if diplo_cnt > 0:
                    off, nb = _append_blob(diplo_bytes)
                    minor_specs["diplo"] = {
                        "policy_id": diplo_pid,
                        "policy_version": diplo_ver,
                        "num_records": diplo_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

    if eff_civics:
        civics_bytes = _read_first_existing(
            gpath, ("traj_civics.ctraj", "civics.ctraj", "traj_civics.cfr1", "civics.cfr1")
        )
        if civics_bytes:
            try:
                civics_cnt = count_packed_traj_records(
                    civics_bytes,
                    expected_magic=CFR1_MAGIC,
                    max_cands=_CFR1_MAX_CANDS,
                    fixed_floats=_CFR1_FIXED_FLOATS,
                    cand_stride_floats=_CFR1_CAND_STRIDE,
                )
                if civics_cnt > 0:
                    off, nb = _append_blob(civics_bytes)
                    minor_specs["civics"] = {
                        "policy_id": civics_pid,
                        "policy_version": civics_ver,
                        "num_records": civics_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

    if eff_econ:
        econ_bytes = _read_first_existing(
            gpath, ("econ.cvtraj", "traj_econ.etraj", "econ.etraj", "traj_econ.etr1", "econ.etr1")
        )
        if econ_bytes:
            try:
                econ_cnt = count_packed_traj_records(
                    econ_bytes,
                    expected_magic=ETR1_MAGIC,
                    max_cands=_ETR1_MAX_CANDS,
                    fixed_floats=_ETR1_FIXED_FLOATS,
                    cand_stride_floats=_ETR1_CAND_STRIDE,
                )
                if econ_cnt > 0:
                    off, nb = _append_blob(econ_bytes)
                    minor_specs["econ"] = {
                        "policy_id": econ_pid,
                        "policy_version": econ_ver,
                        "num_records": econ_cnt,
                        "offset": off,
                        "nbytes": nb,
                    }
            except Exception:
                pass

    if not has_major and not minor_specs and not (eval_only and outcomes is not None):
        return None

    # Serialize player_stats / asi_stats cleanly (JSON list of [arch, dict])
    stats_json = [[arch, vals] for arch, vals in player_stats]
    schema_ver_out = COEV1_SCHEMA_VERSION_V2 if has_entities else COEV1_SCHEMA_VERSION
    manifest: Dict[str, Any] = {
        "schema_version": schema_ver_out,
        "match_spec": spec,
        "match_id": match_id,
        "bucket": bucket,
        "handicap": handicap,
        "handicap_pct": handicap_pct,
        "num_civs": num_civs,
        "major_mask": major_mask,
        "major_policy_id": major_pid,
        "major_policy_version": major_ver,
        "major_opp_policy_id": major_opp_pid,
        "sharp_opp_archetype": sharp_opp_arch,
        "fork_group_id": fork_group_id,
        "fork_k": fork_k,
        "root_id": root_id,
        "save_turn": save_turn,
        "true_victory_rollout": true_victory_rollout,
        "spec_turns": spec_turns_val,
        "eval_only": eval_only,
        "eval_round_id": eval_round_id,
        "eval_suite": eval_suite,
        "nn_won": nn_won,
        "winner_player": winner_player,
        "true_victory": true_victory,
        "max_turn": max_turn,
        "alive_at_end": {str(k): bool(v) for k, v in alive_at_end.items()},
        "player_r_win": {str(k): float(v) for k, v in player_r_win.items()},
        "cities_captured": {str(k): int(v) for k, v in cities_captured.items()},
        "cities_lost": {str(k): int(v) for k, v in cities_lost.items()},
        "player_stats": stats_json,
        "asi_stats": stats_json,
        "cs_alive_at_end": {str(k): bool(v) for k, v in cs_alive_at_end.items()},
        "cs_max_game_turn": int(cs_max_game_turn),
        "minor_gamma": eff_minor_gamma,
        "has_major": has_major,
        "has_aux": has_aux,
        "has_entities": has_entities,
        "num_entity_snaps": num_entity_snaps,
        "major_num_steps": major_num_steps,
        "major_total_cands": major_total_cands,
        "arrays": array_specs,
        "minor_streams": minor_specs,
    }

    hdr_raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    # Pad JSON manifest with ASCII spaces so payload_base = 12 + hdr_len is 8-byte aligned
    hdr_pad = (-(12 + len(hdr_raw))) & 7
    if hdr_pad:
        hdr_bytes = hdr_raw + (b" " * hdr_pad)
    else:
        hdr_bytes = hdr_raw
    hdr_prefix = _COEV1_HDR_STRUCT.pack(COEV1_MAGIC, len(hdr_bytes))

    return b"".join([hdr_prefix, hdr_bytes, *payload_parts])


def unpack_episode_coev1(
    raw_bytes: Union[bytes, bytearray, memoryview],
    *,
    parse_cs_barb: bool = True,
    parse_tact_diplo: bool = True,
    parse_civics: bool = True,
    parse_econ: bool = True,
    received_at: Optional[float] = None,
) -> Optional[ParsedCoEvEpisode]:
    """Zero-copy learner-side unpacker for `COEV1BIN` (<1 ms on HTTP handler thread).

    All Major NumPy arrays are zero-copy `np.frombuffer(memoryview(raw_bytes), ...)` views
    aligned on 8-byte boundaries. Minor raw streams are compact byte slices so minor ring
    buffers never retain references to the larger Major buffer.
    """
    owner_bytes = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
    mv = memoryview(owner_bytes)
    total = len(mv)
    if total < _COEV1_HDR_STRUCT.size:
        raise ValueError(f"COEV1BIN payload too short: {total} B")

    magic, hdr_len = _COEV1_HDR_STRUCT.unpack_from(mv, 0)
    if magic != COEV1_MAGIC:
        raise ValueError(f"Invalid COEV1BIN magic: {magic!r}")
    payload_base = _COEV1_HDR_STRUCT.size + hdr_len
    if hdr_len <= 0 or payload_base > total:
        raise ValueError(f"Invalid COEV1BIN hdr_len={hdr_len} for payload size {total}")
    if (payload_base & 7) != 0:
        raise ValueError(f"COEV1BIN payload_base={payload_base} is not 8-byte aligned")

    manifest = json.loads(mv[_COEV1_HDR_STRUCT.size : payload_base].tobytes().decode("utf-8"))
    schema_ver = int(manifest.get("schema_version", 0))
    if schema_ver not in (COEV1_SCHEMA_VERSION, COEV1_SCHEMA_VERSION_V2):
        raise ValueError(f"Unsupported COEV1BIN schema_version={schema_ver}")

    now = float(received_at) if received_at is not None else time.time()
    match_id = str(manifest.get("match_id") or f"ep_{int(now * 1000)}")
    bucket = str(manifest.get("bucket") or "latest_coev")
    handicap = str(manifest.get("handicap") or "HANDICAP_PRINCE")
    handicap_pct = int(manifest.get("handicap_pct", 100))
    num_civs = int(manifest.get("num_civs", 6))
    major_mask = int(manifest.get("major_mask", -1))
    major_pid = str(manifest.get("major_policy_id") or "major_v0")
    major_ver = int(manifest.get("major_policy_version", 0))
    major_opp_pid = manifest.get("major_opp_policy_id")
    if major_opp_pid is not None:
        major_opp_pid = str(major_opp_pid)
    sharp_opp_arch = manifest.get("sharp_opp_archetype")
    if sharp_opp_arch is not None:
        sharp_opp_arch = str(sharp_opp_arch)
    fork_group_id_raw = manifest.get("fork_group_id")
    fork_group_id: Optional[str] = str(fork_group_id_raw) if fork_group_id_raw else None
    fork_k = int(manifest.get("fork_k") or 0)
    ms_raw = manifest.get("match_spec") or {}
    root_id_raw = manifest.get("root_id") if manifest.get("root_id") is not None else ms_raw.get("root_id")
    root_id: Optional[str] = str(root_id_raw) if root_id_raw else None
    save_turn = int(
        manifest.get("save_turn")
        if manifest.get("save_turn") is not None
        else (ms_raw.get("save_turn") or 0)
    )
    true_victory_rollout = bool(
        manifest.get("true_victory_rollout", ms_raw.get("true_victory_rollout", False))
    )
    spec_turns_val = int(
        manifest.get("spec_turns")
        if manifest.get("spec_turns") is not None
        else (ms_raw.get("turns") or 0)
    )
    eval_only = bool(manifest.get("eval_only", ms_raw.get("eval_only", False)))
    eval_round_id_raw = (
        manifest.get("eval_round_id")
        if manifest.get("eval_round_id") is not None
        else ms_raw.get("eval_round_id")
    )
    eval_round_id: Optional[str] = str(eval_round_id_raw) if eval_round_id_raw else None
    eval_suite_raw = (
        manifest.get("eval_suite")
        if manifest.get("eval_suite") is not None
        else ms_raw.get("eval_suite")
    )
    eval_suite: Optional[str] = str(eval_suite_raw) if eval_suite_raw else None
    nn_won_raw = manifest.get("nn_won")
    nn_won: Optional[bool] = None if nn_won_raw is None else bool(nn_won_raw)
    winner_player = int(manifest.get("winner_player", -1))

    player_r_win = {int(k): float(v) for k, v in (manifest.get("player_r_win") or {}).items()}
    cities_captured = {int(k): int(v) for k, v in (manifest.get("cities_captured") or {}).items()}
    cities_lost = {int(k): int(v) for k, v in (manifest.get("cities_lost") or {}).items()}

    # 1. Zero-copy Major arrays (slice off trailing minor blobs so _major_ring never pins them!)
    major_game: Optional[CoEvParsedGame] = None
    if bool(manifest.get("has_major", False)):
        arrays_list = manifest.get("arrays") or ()
        major_end = 0
        for spec_entry in arrays_list:
            name, _dt_str, _shape_list, rel_off, nbytes = spec_entry
            rel_off_i = int(rel_off)
            nbytes_i = int(nbytes)
            end_i = rel_off_i + nbytes_i
            if rel_off_i < 0 or nbytes_i < 0 or payload_base + end_i > total:
                raise ValueError(
                    f"COEV1BIN array {name!r} out of bounds: off={payload_base + rel_off_i} nb={nbytes_i} total={total}"
                )
            if end_i > major_end:
                major_end = end_i

        if payload_base + major_end < total:
            major_buf = owner_bytes[payload_base : payload_base + major_end]
            major_mv = memoryview(major_buf)
            major_base = 0
            major_owner = major_buf
        else:
            major_mv = mv
            major_base = payload_base
            major_owner = owner_bytes

        arrs: Dict[str, np.ndarray] = {}
        for spec_entry in arrays_list:
            name, dt_str, shape_list, rel_off, nbytes = spec_entry
            rel_off_i = int(rel_off)
            nbytes_i = int(nbytes)
            dt = np.dtype(dt_str)
            shape = tuple(int(d) for d in shape_list)
            count = 1
            for d in shape:
                count *= d
            if count * dt.itemsize != nbytes_i:
                raise ValueError(f"COEV1BIN array {name!r} size mismatch: {count}*{dt.itemsize} != {nbytes_i}")
            if nbytes_i == 0:
                arrs[name] = np.empty(shape, dtype=dt)
            else:
                arrs[name] = np.frombuffer(major_mv, dtype=dt, count=count, offset=major_base + rel_off_i).reshape(shape)

        # Validate ragged cand_offsets bounds strictly before exposing views
        n_steps = int(arrs["hook_id"].shape[0])
        cand_offsets = arrs["cand_offsets"]
        flat_base = arrs["flat_base"]
        flat_cands = arrs["flat_cands"]
        if cand_offsets.shape != (n_steps + 1,):
            raise ValueError(
                f"COEV1BIN cand_offsets shape mismatch: {cand_offsets.shape} vs ({n_steps + 1},)"
            )
        if int(cand_offsets[0]) != 0:
            raise ValueError(f"COEV1BIN cand_offsets[0]={int(cand_offsets[0])} != 0")
        total_cands = int(cand_offsets[-1])
        if total_cands != int(flat_base.shape[0]) or total_cands != int(flat_cands.shape[0]):
            raise ValueError(
                f"COEV1BIN cand_offsets[-1]={total_cands} != flat_base={flat_base.shape[0]}/flat_cands={flat_cands.shape[0]}"
            )
        if n_steps > 0:
            diffs = cand_offsets[1:] - cand_offsets[:-1]
            if not (
                np.array_equal(diffs, arrs["num_cands"])
                and bool(np.all((arrs["num_cands"] >= 1) & (arrs["num_cands"] <= MAX_CANDS)))
            ):
                raise ValueError("COEV1BIN cand_offsets/num_cands mismatch or out-of-range num_cands")

        # Optional v4 ragged world-entity arrays (COEV1BIN schema_version=2)
        has_ent_v2 = bool(schema_ver >= COEV1_SCHEMA_VERSION_V2 and manifest.get("has_entities", False))
        step_to_snap: Optional[np.ndarray] = None
        ent_city_offsets: Optional[np.ndarray] = None
        ent_opp_offsets: Optional[np.ndarray] = None
        ent_unit_offsets: Optional[np.ndarray] = None
        ent_cities_flat: Optional[np.ndarray] = None
        ent_opps_flat: Optional[np.ndarray] = None
        ent_units_flat: Optional[np.ndarray] = None
        if has_ent_v2:
            step_to_snap = arrs["step_to_snap"]
            ent_city_offsets = arrs["ent_city_offsets"]
            ent_opp_offsets = arrs["ent_opp_offsets"]
            ent_unit_offsets = arrs["ent_unit_offsets"]
            ent_cities_flat = arrs["ent_cities_flat"]
            ent_opps_flat = arrs["ent_opps_flat"]
            ent_units_flat = arrs["ent_units_flat"]
            if step_to_snap.shape != (n_steps,):
                raise ValueError(f"COEV1BIN step_to_snap shape mismatch: {step_to_snap.shape} vs ({n_steps},)")
            n_snaps = int(ent_city_offsets.shape[0]) - 1
            if (
                n_snaps < 0
                or ent_opp_offsets.shape != (n_snaps + 1,)
                or ent_unit_offsets.shape != (n_snaps + 1,)
            ):
                raise ValueError("COEV1BIN entity offset array shape mismatch")
            for lbl, offs, flat_a, k_lim, d_exp in (
                ("city", ent_city_offsets, ent_cities_flat, ENT_K_CITY_MAX, ENT_D_CITY),
                ("opp", ent_opp_offsets, ent_opps_flat, ENT_K_OPP_MAX, ENT_D_OPP),
                ("unit", ent_unit_offsets, ent_units_flat, ENT_K_UNIT_MAX, ENT_D_UNIT),
            ):
                if int(offs[0]) != 0 or int(offs[-1]) != int(flat_a.shape[0]):
                    raise ValueError(f"COEV1BIN ent_{lbl}_offsets bounds mismatch")
                if flat_a.ndim != 2 or int(flat_a.shape[1]) != d_exp:
                    raise ValueError(f"COEV1BIN ent_{lbl}_flat shape mismatch: {flat_a.shape}")
                if n_snaps > 0:
                    cnts = offs[1:] - offs[:-1]
                    if not bool(np.all((cnts >= 0) & (cnts <= k_lim))):
                        raise ValueError(f"COEV1BIN ent_{lbl} counts out of range [0, {k_lim}]")
            if n_steps > 0 and not bool(np.all((step_to_snap >= -1) & (step_to_snap < n_snaps))):
                raise ValueError(f"COEV1BIN step_to_snap out of range [-1, {n_snaps})")

        traj = ParsedMajorTraj(
            turn=arrs["turn"],
            player_id=arrs["player_id"],
            civ_id=arrs["civ_id"],
            hook_id=arrs["hook_id"],
            num_cands=arrs["num_cands"],
            chosen_idx=arrs["chosen_idx"],
            temp=arrs["temp"],
            log_prob=arrs["log_prob"],
            z=arrs["z"],
            s=arrs["s"],
            flat_base=flat_base,
            flat_cands=flat_cands,
            cand_offsets=cand_offsets,
            step_to_snap=step_to_snap,
            ent_city_offsets=ent_city_offsets,
            ent_opp_offsets=ent_opp_offsets,
            ent_unit_offsets=ent_unit_offsets,
            ent_cities_flat=ent_cities_flat,
            ent_opps_flat=ent_opps_flat,
            ent_units_flat=ent_units_flat,
            _owner_buf=major_owner,
        )
        raw_stats = manifest.get("player_stats")
        if raw_stats is None:
            raw_stats = manifest.get("asi_stats") or []
        player_stats: List[Tuple[Optional[str], Dict[str, float]]] = [
            (item[0] if item[0] is None else str(item[0]), {str(mk): float(mv_v) for mk, mv_v in item[1].items()})
            for item in raw_stats
        ]
        alive_at_end = {int(k): bool(v) for k, v in (manifest.get("alive_at_end") or {}).items()}
        has_aux = bool(manifest.get("has_aux", False))
        major_game = CoEvParsedGame(
            traj=traj,
            r_win=arrs["r_win"],
            r_shape=arrs["r_shape"],
            player_stats=player_stats,
            received_at=now,
            true_victory=bool(manifest.get("true_victory", False)),
            alive_at_end=alive_at_end,
            max_turn=int(manifest.get("max_turn", 0)),
            terminal_r_win=arrs["terminal_r_win"],
            bucket=bucket,
            aux_horizon_targets=arrs["aux_horizon_targets"] if has_aux else None,
            aux_horizon_mask=arrs["aux_horizon_mask"] if has_aux else None,
            aux_next_delta=arrs["aux_next_delta"] if has_aux else None,
            aux_next_delta_mask=arrs["aux_next_delta_mask"] if has_aux else None,
            scenario_ctx=arrs["scenario_ctx"],
            policy_version=major_ver,
            fork_group_id=fork_group_id,
            fork_k=fork_k,
            root_id=root_id,
            save_turn=save_turn,
            true_victory_rollout=true_victory_rollout,
            spec_turns=spec_turns_val,
        )

    # 2. Minor streams (compact raw byte slices; zero Major buffer retention)
    minor_specs = manifest.get("minor_streams") or {}
    minor_gamma = float(manifest.get("minor_gamma", 0.97))

    def _slice_minor_bytes(meta: Dict[str, Any]) -> bytes:
        rel_off_i = int(meta["offset"])
        nbytes_i = int(meta["nbytes"])
        abs_off = payload_base + rel_off_i
        if rel_off_i < 0 or nbytes_i < 0 or abs_off + nbytes_i > total:
            raise ValueError(f"COEV1BIN minor stream out of bounds: off={abs_off} nb={nbytes_i} total={total}")
        return owner_bytes[abs_off : abs_off + nbytes_i]

    cs_stream: Optional[ParsedRoleStream] = None
    barb_stream: Optional[ParsedRoleStream] = None
    if parse_cs_barb:
        cs_meta = minor_specs.get("cs")
        if cs_meta and int(cs_meta.get("num_records", 0)) > 0:
            cs_alive_map = {int(k): bool(v) for k, v in (manifest.get("cs_alive_at_end") or {}).items()}
            cs_stream = ParsedRoleStream(
                role_name="citystate",
                policy_id=str(cs_meta.get("policy_id") or "cs_v0"),
                policy_version=int(cs_meta.get("policy_version", 0)),
                records=[],
                returns=np.empty(0, dtype=np.float32),
                received_at=now,
                raw_bytes=_slice_minor_bytes(cs_meta),
                num_records=int(cs_meta["num_records"]),
                match_id=match_id,
                alive_at_end=cs_alive_map,
                max_game_turn=int(manifest.get("cs_max_game_turn", 0)),
                minor_gamma=minor_gamma,
            )

        barb_meta = minor_specs.get("barb")
        if barb_meta and int(barb_meta.get("num_records", 0)) > 0:
            barb_stream = ParsedRoleStream(
                role_name="barbarian",
                policy_id=str(barb_meta.get("policy_id") or "barb_v0"),
                policy_version=int(barb_meta.get("policy_version", 0)),
                records=[],
                returns=np.empty(0, dtype=np.float32),
                received_at=now,
                raw_bytes=_slice_minor_bytes(barb_meta),
                num_records=int(barb_meta["num_records"]),
                match_id=match_id,
                minor_gamma=minor_gamma,
            )

    tact_stream: Optional[ParsedTacticalStream] = None
    diplo_stream: Optional[ParsedDiploStream] = None
    if parse_tact_diplo:
        tact_meta = minor_specs.get("tact")
        if tact_meta and int(tact_meta.get("num_records", 0)) > 0:
            tact_stream = ParsedTacticalStream(
                policy_id=str(tact_meta.get("policy_id") or "tact_v0"),
                policy_version=int(tact_meta.get("policy_version", -1)),
                raw_bytes=_slice_minor_bytes(tact_meta),
                num_records=int(tact_meta["num_records"]),
                received_at=now,
                match_id=match_id,
                player_r_win=dict(player_r_win),
                cities_captured=dict(cities_captured),
                cities_lost=dict(cities_lost),
                major_mask=major_mask,
            )

        diplo_meta = minor_specs.get("diplo")
        if diplo_meta and int(diplo_meta.get("num_records", 0)) > 0:
            diplo_stream = ParsedDiploStream(
                policy_id=str(diplo_meta.get("policy_id") or "diplo_v0"),
                policy_version=int(diplo_meta.get("policy_version", -1)),
                raw_bytes=_slice_minor_bytes(diplo_meta),
                num_records=int(diplo_meta["num_records"]),
                received_at=now,
                match_id=match_id,
                player_r_win=dict(player_r_win),
                cities_captured=dict(cities_captured),
                cities_lost=dict(cities_lost),
                major_mask=major_mask,
            )

    civics_stream: Optional[ParsedCivicsStream] = None
    if parse_civics:
        civics_meta = minor_specs.get("civics")
        if civics_meta and int(civics_meta.get("num_records", 0)) > 0:
            civics_stream = ParsedCivicsStream(
                policy_id=str(civics_meta.get("policy_id") or "civics_v0"),
                policy_version=int(civics_meta.get("policy_version", -1)),
                raw_bytes=_slice_minor_bytes(civics_meta),
                num_records=int(civics_meta["num_records"]),
                received_at=now,
                match_id=match_id,
                player_r_win=dict(player_r_win),
                major_mask=major_mask,
            )

    econ_stream: Optional[ParsedEconStream] = None
    if parse_econ:
        econ_meta = minor_specs.get("econ")
        if econ_meta and int(econ_meta.get("num_records", 0)) > 0:
            econ_stream = ParsedEconStream(
                policy_id=str(econ_meta.get("policy_id") or "econ_v0"),
                policy_version=int(econ_meta.get("policy_version", -1)),
                raw_bytes=_slice_minor_bytes(econ_meta),
                num_records=int(econ_meta["num_records"]),
                received_at=now,
                match_id=match_id,
                player_r_win=dict(player_r_win),
                major_mask=major_mask,
            )

    if (
        not eval_only
        and major_game is None
        and cs_stream is None
        and barb_stream is None
        and tact_stream is None
        and diplo_stream is None
        and civics_stream is None
        and econ_stream is None
    ):
        return None

    return ParsedCoEvEpisode(
        match_id=match_id,
        bucket=bucket,
        major_policy_id=major_pid,
        major_policy_version=major_ver,
        major_game=major_game,
        cs_stream=cs_stream,
        barb_stream=barb_stream,
        received_at=now,
        tact_stream=tact_stream,
        diplo_stream=diplo_stream,
        civics_stream=civics_stream,
        econ_stream=econ_stream,
        handicap=handicap,
        handicap_pct=handicap_pct,
        major_mask=major_mask,
        nn_won=nn_won,
        major_opp_policy_id=major_opp_pid,
        num_civs=num_civs,
        sharp_opp_archetype=sharp_opp_arch,
        winner_player=winner_player,
        fork_group_id=fork_group_id,
        fork_k=fork_k,
        root_id=root_id,
        save_turn=save_turn,
        true_victory_rollout=true_victory_rollout,
        spec_turns=spec_turns_val,
        eval_only=eval_only,
        eval_round_id=eval_round_id,
        eval_suite=eval_suite,
    )
