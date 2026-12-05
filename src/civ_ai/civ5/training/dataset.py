"""Fast binary .cvtraj v2 reader, Civ V CSV parser, and 10D decomposed return computation.

Exact `.cvtraj` v2 binary layout matches docs/BINARY_CONTRACT_V2.md byte-for-byte:
  - Header (`<IHBBBBBBff`, 20 bytes):
      uint32 magic (0x54524132 = "TRA2"), uint16 turn, uint8 player_id,
      uint8 civ_id (0..47), uint8 hook_id (0..6), uint8 num_cands (1..16),
      uint8 chosen_idx (0..num_cands-1), uint8 reserved (0),
      float32 temp, float32 log_prob
  - Payload (float32):
      z[10], m[16], s[48], base_scores[K], cands[K * 24]

Computes decomposed long-horizon returns:
  - R_win: relative victory / score-share outcome across all majors (never raw score!)
  - R_shape(z): 10D potential-based + terminal style returns weighted by personality `z`
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]
    _HAS_TORCH = False

try:
    from civ_ai.civ5.models.major_v2 import (
        CVTRAJ_MAGIC,
        D_C,
        D_M,
        D_S,
        D_Z,
        MAX_CANDS,
        NUM_CIVS,
        NUM_HOOKS,
    )
except ImportError:
    # Pure-NumPy fallback constants (exact match to docs/BINARY_CONTRACT_V2.md & model_v2.py)
    CVTRAJ_MAGIC = 0x54524132  # "TRA2" (little-endian)
    NUM_HOOKS = 7
    NUM_CIVS = 48
    D_Z = 10
    D_M = 16
    D_S = 48
    D_C = 24
    MAX_CANDS = 16

MAX_HOOKS = 8  # H0..H6 (legacy 7-hook) + H7_PEACE_TREATY (Wave 13 Split Peace)

# 20-byte little-endian record header (docs/BINARY_CONTRACT_V2.md section 2):
# uint32 magic, uint16 turn, uint8 player_id, uint8 civ_id, uint8 hook_id,
# uint8 num_cands, uint8 chosen_idx, uint8 reserved, float32 temp, float32 log_prob
TRAJ_HEADER_STRUCT_V2 = struct.Struct("<IHBBBBBBff")
assert TRAJ_HEADER_STRUCT_V2.size == 20
_TRAJ_SCAN_STRUCT_V2 = struct.Struct("<I4xBBB")
_TRAJ_SCAN_PT_STRUCT_V2 = struct.Struct("<IHBBBBB")
_CAND_MASK_LUT_V2 = (np.arange(MAX_CANDS)[None, :] < np.arange(MAX_CANDS + 1)[:, None])
_FIXED_PAYLOAD_FLOATS_V2 = D_Z + D_M + D_S
_CAND_STRIDE_FLOATS_V2 = 1 + D_C

# v4 Compact World-Entity Snapshot record ("ENT1", docs/v4_world_entity_encoder_spec.md Sec 4.2)
ENT1_MAGIC = 0x31544E45  # "ENT1" (little-endian)
ENT1_HEADER_STRUCT = struct.Struct("<IHBBBBHI")
assert ENT1_HEADER_STRUCT.size == 16
ENT_K_CITY_MAX = 12
ENT_D_CITY = 16
ENT_K_OPP_MAX = 5
ENT_D_OPP = 16
ENT_K_UNIT_MAX = 16
ENT_D_UNIT = 12
_U32_STRUCT = struct.Struct("<I")


# ---------------------------------------------------------------------------
# Binary .cvtraj v2 Reader & Writer (+ Interleaved v4 ENT1 Snapshot Support)
# ---------------------------------------------------------------------------
@dataclass
class TrajBatchV2:
    """Compact columnar arrays parsed from one or more v2 `.cvtraj` files."""

    turn: np.ndarray          # [N] int32
    player_id: np.ndarray     # [N] int32
    civ_id: np.ndarray        # [N] int64
    hook_id: np.ndarray       # [N] int64
    num_cands: np.ndarray     # [N] int32
    chosen_idx: np.ndarray    # [N] int64
    temp: np.ndarray          # [N] float32
    log_prob: np.ndarray      # [N] float32
    z: np.ndarray             # [N, D_Z] float32
    m: np.ndarray             # [N, D_M] float32
    s: np.ndarray             # [N, D_S] float32
    base_scores: np.ndarray   # [N, MAX_CANDS] float32 (padded with 0.0)
    cands: np.ndarray         # [N, MAX_CANDS, D_C] float32 (padded with 0.0)
    cand_mask: np.ndarray     # [N, MAX_CANDS] bool
    # Optional v4 deduplicated ragged world-entity snapshot table (None for pure TRA2 streams)
    step_to_snap: Optional[np.ndarray] = None       # [N] int32 (-1 if no snapshot)
    ent_city_offsets: Optional[np.ndarray] = None   # [N_snap + 1] int64
    ent_opp_offsets: Optional[np.ndarray] = None    # [N_snap + 1] int64
    ent_unit_offsets: Optional[np.ndarray] = None   # [N_snap + 1] int64
    ent_cities_flat: Optional[np.ndarray] = None    # [sum_n_c, 16] float32
    ent_opps_flat: Optional[np.ndarray] = None      # [sum_n_o, 16] float32
    ent_units_flat: Optional[np.ndarray] = None     # [sum_n_u, 12] float32

    def __len__(self) -> int:
        return int(self.turn.shape[0])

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


def write_ent1_record(
    fp,
    turn: int,
    player_id: int,
    cities: np.ndarray,
    opps: np.ndarray,
    units: np.ndarray,
    flags: int = 0,
    snap_seq: int = 0,
) -> None:
    """Append a single v4 `ENT1` ragged world-entity snapshot record."""
    c_arr = np.asarray(cities, dtype="<f4").reshape(-1, ENT_D_CITY)
    o_arr = np.asarray(opps, dtype="<f4").reshape(-1, ENT_D_OPP)
    u_arr = np.asarray(units, dtype="<f4").reshape(-1, ENT_D_UNIT)
    n_city = int(c_arr.shape[0])
    n_opp = int(o_arr.shape[0])
    n_unit = int(u_arr.shape[0])
    if not (0 <= n_city <= ENT_K_CITY_MAX):
        raise ValueError(f"n_city must be in 0..{ENT_K_CITY_MAX}, got {n_city}")
    if not (0 <= n_opp <= ENT_K_OPP_MAX):
        raise ValueError(f"n_opp must be in 0..{ENT_K_OPP_MAX}, got {n_opp}")
    if not (0 <= n_unit <= ENT_K_UNIT_MAX):
        raise ValueError(f"n_unit must be in 0..{ENT_K_UNIT_MAX}, got {n_unit}")
    hdr = ENT1_HEADER_STRUCT.pack(
        ENT1_MAGIC,
        int(turn) & 0xFFFF,
        int(player_id) & 0xFF,
        n_city,
        n_opp,
        n_unit,
        int(flags) & 0xFFFF,
        int(snap_seq) & 0xFFFFFFFF,
    )
    fp.write(hdr)
    if n_city > 0:
        fp.write(c_arr.tobytes())
    if n_opp > 0:
        fp.write(o_arr.tobytes())
    if n_unit > 0:
        fp.write(u_arr.tobytes())


def _extract_ent1_tables(
    mv: memoryview,
    ent_recs: List[Tuple[int, int, int, int]],
    step_snap_list: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack scanned `ENT1` record spans into compact ragged NumPy arrays."""
    n_snap = len(ent_recs)
    step_to_snap = np.asarray(step_snap_list, dtype=np.int32)
    c_counts = np.empty(n_snap, dtype=np.int64)
    o_counts = np.empty(n_snap, dtype=np.int64)
    u_counts = np.empty(n_snap, dtype=np.int64)
    for i, (_pos, nc, no, nu) in enumerate(ent_recs):
        c_counts[i] = nc
        o_counts[i] = no
        u_counts[i] = nu

    city_offs = np.zeros(n_snap + 1, dtype=np.int64)
    opp_offs = np.zeros(n_snap + 1, dtype=np.int64)
    unit_offs = np.zeros(n_snap + 1, dtype=np.int64)
    np.cumsum(c_counts, dtype=np.int64, out=city_offs[1:])
    np.cumsum(o_counts, dtype=np.int64, out=opp_offs[1:])
    np.cumsum(u_counts, dtype=np.int64, out=unit_offs[1:])

    cities_flat = np.empty((int(city_offs[-1]), ENT_D_CITY), dtype=np.float32)
    opps_flat = np.empty((int(opp_offs[-1]), ENT_D_OPP), dtype=np.float32)
    units_flat = np.empty((int(unit_offs[-1]), ENT_D_UNIT), dtype=np.float32)

    hdr_b = ENT1_HEADER_STRUCT.size
    for i, (pos, nc, no, nu) in enumerate(ent_recs):
        p = pos + hdr_b
        if nc > 0:
            nb = nc * ENT_D_CITY * 4
            cities_flat[city_offs[i] : city_offs[i + 1]] = np.frombuffer(
                mv, dtype="<f4", count=nc * ENT_D_CITY, offset=p
            ).reshape(nc, ENT_D_CITY)
            p += nb
        if no > 0:
            nb = no * ENT_D_OPP * 4
            opps_flat[opp_offs[i] : opp_offs[i + 1]] = np.frombuffer(
                mv, dtype="<f4", count=no * ENT_D_OPP, offset=p
            ).reshape(no, ENT_D_OPP)
            p += nb
        if nu > 0:
            units_flat[unit_offs[i] : unit_offs[i + 1]] = np.frombuffer(
                mv, dtype="<f4", count=nu * ENT_D_UNIT, offset=p
            ).reshape(nu, ENT_D_UNIT)

    return step_to_snap, city_offs, opp_offs, unit_offs, cities_flat, opps_flat, units_flat


def write_cvtraj_v2_record(
    fp,
    turn: int,
    player_id: int,
    civ_id: int,
    hook_id: int,
    chosen_idx: int,
    temp: float,
    log_prob: float,
    z: np.ndarray,
    m: np.ndarray,
    s: np.ndarray,
    base_scores: np.ndarray,
    cands: np.ndarray,
) -> None:
    """Append a single v2 `.cvtraj` record in exact BINARY_CONTRACT_V2.md layout."""
    num_cands = int(base_scores.shape[0])
    if not (1 <= num_cands <= MAX_CANDS):
        raise ValueError(f"num_cands must be in 1..{MAX_CANDS}, got {num_cands}")
    if not (0 <= chosen_idx < num_cands):
        raise ValueError(f"chosen_idx {chosen_idx} out of range for num_cands={num_cands}")
    if not (0 <= hook_id < MAX_HOOKS):
        raise ValueError(f"hook_id {hook_id} out of range (0..{MAX_HOOKS - 1})")
    civ_clamped = max(0, min(NUM_CIVS - 1, int(civ_id)))

    z_arr = np.asarray(z, dtype="<f4").reshape(D_Z)
    m_arr = np.asarray(m, dtype="<f4").reshape(D_M)
    s_arr = np.asarray(s, dtype="<f4").reshape(D_S)
    b_arr = np.asarray(base_scores, dtype="<f4").reshape(num_cands)
    c_arr = np.asarray(cands, dtype="<f4").reshape(num_cands * D_C)

    hdr = TRAJ_HEADER_STRUCT_V2.pack(
        CVTRAJ_MAGIC,
        int(turn),
        int(player_id),
        civ_clamped,
        int(hook_id),
        num_cands,
        int(chosen_idx),
        0,
        float(temp),
        float(log_prob),
    )
    fp.write(hdr)
    fp.write(z_arr.tobytes())
    fp.write(m_arr.tobytes())
    fp.write(s_arr.tobytes())
    fp.write(b_arr.tobytes())
    fp.write(c_arr.tobytes())


def read_cvtraj_v2_bytes(raw: Union[bytes, bytearray, memoryview], source: str = "<bytes>") -> TrajBatchV2:
    """Parse raw v2 `.cvtraj` bytes (pure `TRA2` or interleaved `ENT1`+`TRA2`) into columnar NumPy arrays.

    Uses aligned `np.frombuffer` views and per-`num_cands` grouped gather for fast
    C-level extraction while preserving exact magic, bounds, and truncated-tail checks.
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
                # Truncated trailing record; stop cleanly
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
        return TrajBatchV2(
            turn=np.empty(0, dtype=np.int32),
            player_id=np.empty(0, dtype=np.int32),
            civ_id=np.empty(0, dtype=np.int64),
            hook_id=np.empty(0, dtype=np.int64),
            num_cands=np.empty(0, dtype=np.int32),
            chosen_idx=np.empty(0, dtype=np.int64),
            temp=np.empty(0, dtype=np.float32),
            log_prob=np.empty(0, dtype=np.float32),
            z=np.empty((0, D_Z), dtype=np.float32),
            m=np.empty((0, D_M), dtype=np.float32),
            s=np.empty((0, D_S), dtype=np.float32),
            base_scores=np.zeros((0, MAX_CANDS), dtype=np.float32),
            cands=np.zeros((0, MAX_CANDS, D_C), dtype=np.float32),
            cand_mask=np.zeros((0, MAX_CANDS), dtype=bool),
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

    z_arr = np.empty((n, D_Z), dtype=np.float32)
    m_arr = np.empty((n, D_M), dtype=np.float32)
    s_arr = np.empty((n, D_S), dtype=np.float32)
    base_arr = np.zeros((n, MAX_CANDS), dtype=np.float32)
    cands_arr = np.zeros((n, MAX_CANDS, D_C), dtype=np.float32)
    mask_arr = _CAND_MASK_LUT_V2[ncands_arr].copy()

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
        for st in range(0, rows.size, 1024):
            r_sl = rows[st : st + 1024]
            block = f32_view[pay_u32[r_sl, None] + idx_rel[None, :]]
            z_arr[r_sl] = block[:, :p0]
            m_arr[r_sl] = block[:, p0:p1]
            s_arr[r_sl] = block[:, p1:p2]
            base_arr[r_sl, :nc] = block[:, p2:p3]
            cands_arr[r_sl, :nc] = block[:, p3:].reshape(-1, nc, D_C)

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

    return TrajBatchV2(
        turn=turn_arr,
        player_id=player_arr,
        civ_id=civ_arr,
        hook_id=hook_arr,
        num_cands=ncands_arr,
        chosen_idx=chosen_arr,
        temp=temp_arr,
        log_prob=logp_arr,
        z=z_arr,
        m=m_arr,
        s=s_arr,
        base_scores=base_arr,
        cands=cands_arr,
        cand_mask=mask_arr,
        step_to_snap=step_to_snap,
        ent_city_offsets=ent_city_offsets,
        ent_opp_offsets=ent_opp_offsets,
        ent_unit_offsets=ent_unit_offsets,
        ent_cities_flat=ent_cities_flat,
        ent_opps_flat=ent_opps_flat,
        ent_units_flat=ent_units_flat,
    )


def read_cvtraj_v2(path: Union[str, Path]) -> TrajBatchV2:
    """Parse a v2 `.cvtraj` binary file into columnar NumPy arrays."""
    p = Path(path)
    return read_cvtraj_v2_bytes(p.read_bytes(), source=str(p))


# ---------------------------------------------------------------------------
# Game CSV Parsing & 10D Share-Based Decomposed Returns
# ---------------------------------------------------------------------------
def _safe_float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _safe_int(row: Dict[str, str], key: str, default: int = 0) -> int:
    val = row.get(key)
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


@dataclass
class GameOutcomeTableV2:
    """Per-game parsed tables for computing R_win and 10D potential-based R_shape(z)."""

    max_turn: int
    players: List[int]
    terminal_r_win: Dict[int, float]                # player_id -> terminal R_win
    potentials: Dict[int, Dict[int, np.ndarray]]    # player_id -> {turn -> Phi[10]}
    sorted_turns: List[int]
    true_victory: bool = False
    winner_player: int = -1
    alive_at_end: Dict[int, bool] = field(default_factory=dict)
    cities_captured: Dict[int, int] = field(default_factory=dict)
    cities_lost: Dict[int, int] = field(default_factory=dict)
    city_potentials: Dict[int, Dict[int, float]] = field(default_factory=dict)
    city_cap_potentials: Dict[int, Dict[int, float]] = field(default_factory=dict)
    city_loss_potentials: Dict[int, Dict[int, float]] = field(default_factory=dict)
    has_faith_col: bool = False
    has_cs_col: bool = False
    has_culture_col: bool = False
    gpt_centered: Dict[int, Dict[int, float]] = field(default_factory=dict)
    econ_share: Dict[int, Dict[int, float]] = field(default_factory=dict)
    terminal_r_win_score: Dict[int, float] = field(default_factory=dict)
    terminal_r_win_vts: Dict[int, float] = field(default_factory=dict)
    terminal_vts_raw: Dict[int, float] = field(default_factory=dict)
    vts_valid: bool = False
    vts_leader: int = -1
    last_alive_turn: Dict[int, int] = field(default_factory=dict)
    alive_by_turn: Dict[int, Dict[int, bool]] = field(default_factory=dict)


@contextlib.contextmanager
def _open_csv_text(src: Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]):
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


def _csv_source_available(src: Optional[Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]]) -> bool:
    if src is None:
        return False
    if isinstance(src, (bytes, bytearray, memoryview)):
        return len(src) > 0
    if isinstance(src, (io.BytesIO, io.StringIO)):
        return True
    return Path(src).exists()


_RE_STDOUT_GAME_OVER = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)
_RE_VICTORY_ID = re.compile(r"victory_id\s*=\s*(-?\d+)", re.IGNORECASE)


def _read_stdout_text(
    src: Optional[Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]],
) -> str:
    """Read optional civ5-headless stdout from bytes, stream, Path, file-path str, or raw text."""
    if src is None:
        return ""
    if isinstance(src, (bytes, bytearray, memoryview)):
        return bytes(src).decode("utf-8", errors="replace")
    if isinstance(src, io.BytesIO):
        return src.getvalue().decode("utf-8", errors="replace")
    if isinstance(src, io.StringIO):
        return src.getvalue()
    if isinstance(src, Path):
        if src.is_file():
            return src.read_text(encoding="utf-8", errors="replace")
        return ""
    s = str(src)
    if not s:
        return ""
    if "\n" not in s and "\r" not in s and len(s) < 1024:
        try:
            p = Path(s)
            if p.is_file():
                return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return s


# Wave 9A Solvency-Gated VTS weights (zero Wonder points, zero culture distraction on T200):
#   0.24*sci + 0.10*tech + 0.15*prod + 0.15*pop + 0.18*cities + 0.18*mil = 1.00
VTS_CORE_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("science", 0.24),
    ("techs", 0.10),
    ("population", 0.15),
    ("cities", 0.18),
    ("military_might", 0.18),
)
VTS_PROD_WEIGHT: float = 0.15


def compute_vts_unhappy_penalty(happiness: float) -> float:
    """Smooth happiness penalty ONLY below -4 (brief -1..-3 dips when settling cities 3-4 are never punished)."""
    return float(0.20 * min(1.0, max(0.0, (-4.0 - float(happiness)) / 10.0)))


def compute_vts_bankrupt_penalty(gold: float, gpt: float) -> float:
    """Smooth bankruptcy penalty strictly below -3 GPT when gold <= 0 (0.0 at >= -3 GPT, up to 0.20 at <= -23 GPT)."""
    if float(gold) > 0.0:
        return 0.0
    return float(0.20 * min(1.0, max(0.0, (-float(gpt) - 3.0) / 20.0)))


def _compute_vts_raw_from_maps(
    final_rows: Mapping[int, Mapping[str, float]],
    players: Sequence[int],
    alive_at_end: Mapping[int, bool],
    has_vts_cols: bool,
    has_prod_col: bool,
    has_happiness_col: bool,
    has_gold_col: bool,
    has_gpt_col: bool,
) -> Tuple[bool, Dict[int, float], int]:
    """Single-source-of-truth Wave 9A Solvency-Gated VTS computation at a single turn snapshot."""
    alive_players = [p for p in players if alive_at_end.get(p, False)]
    if (not has_vts_cols) or len(alive_players) < 1:
        return False, {}, -1

    core_maps = {
        k: {p: max(float(final_rows[p].get(k, 0.0)), 0.0) for p in alive_players}
        for k, _ in VTS_CORE_WEIGHTS
    }
    core_totals = {k: sum(m.values()) for k, m in core_maps.items()}
    if not all(tot > 1e-6 for tot in core_totals.values()):
        return False, {}, -1

    metric_maps: Dict[str, Dict[int, float]] = dict(core_maps)
    metric_totals: Dict[str, float] = dict(core_totals)
    active_weights: List[Tuple[str, float]] = list(VTS_CORE_WEIGHTS)

    if has_prod_col:
        prod_final_map = {p: max(float(final_rows[p].get("production", 0.0)), 0.0) for p in alive_players}
        prod_final_tot = sum(prod_final_map.values())
        if prod_final_tot > 1e-6:
            metric_maps["production"] = prod_final_map
            metric_totals["production"] = prod_final_tot
            active_weights.append(("production", VTS_PROD_WEIGHT))

    w_sum = sum(w for _, w in active_weights)
    vts_metric_weights = tuple((k, w / w_sum) for k, w in active_weights)

    uniform_alive = 1.0 / float(len(alive_players))
    terminal_vts_raw: Dict[int, float] = {}
    for p in players:
        if not alive_at_end.get(p, False):
            terminal_vts_raw[p] = -1.0
        else:
            vts_val = 0.0
            for k, w_k in vts_metric_weights:
                share_k = metric_maps[k][p] / metric_totals[k]
                s_k = share_k / uniform_alive - 1.0
                vts_val += w_k * s_k
            # Smooth solvency gate: brief -1..-3 happiness dips when settling cities 3-4 are never punished;
            # smooth ramp strictly below -4 up to -0.20 at <= -14;
            # smooth bankruptcy ramp strictly below -3 GPT when gold <= 0 up to -0.20 at <= -23 GPT.
            if has_happiness_col:
                vts_val -= compute_vts_unhappy_penalty(float(final_rows[p].get("happiness", 0.0)))
            if has_gold_col and has_gpt_col:
                vts_val -= compute_vts_bankrupt_penalty(
                    float(final_rows[p].get("gold_raw", 0.0)),
                    float(final_rows[p].get("gpt_raw", 0.0)),
                )
            terminal_vts_raw[p] = float(vts_val)

    vts_leader = max(alive_players, key=lambda p: terminal_vts_raw[p])
    return True, terminal_vts_raw, int(vts_leader)


def compute_vts_winner_from_summary(
    rows: Union[
        Sequence[Mapping[str, Any]],
        str,
        Path,
        bytes,
        bytearray,
        memoryview,
        io.BytesIO,
        io.StringIO,
    ],
    target_turn: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute Wave 9A Solvency-Gated VTS scores and winner from summary.csv rows or CSV source.

    Accepts either an in-memory sequence of row dicts (single-turn or multi-turn) or a
    `summary.csv` path / bytes / StringIO. Evaluates at `target_turn` (nearest recorded turn
    `<= target_turn`) if supplied, else at the final recorded turn.
    """
    raw_rows: List[Mapping[str, Any]]
    fields: set = set()
    if isinstance(rows, (str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO)):
        with _open_csv_text(rows) as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            raw_rows = list(reader)
    else:
        raw_rows = list(rows)
        for r in raw_rows:
            fields.update(r.keys())

    if not raw_rows:
        return {
            "vts_valid": False,
            "vts_leader": -1,
            "vts_raw": {},
            "turn": 0,
            "players": [],
            "alive_players": [],
        }

    has_vts_cols = all(
        col in fields for col in ("science", "techs", "population", "cities", "military_might")
    )
    has_prod_col = "production" in fields
    has_happiness_col = "happiness" in fields
    has_gold_col = "gold" in fields
    has_gpt_col = "gold_per_turn" in fields

    by_turn: Dict[int, Dict[int, Dict[str, float]]] = {}
    players_set = set()
    for row in raw_rows:
        t = _safe_int(row, "turn")
        p = _safe_int(row, "player")
        players_set.add(p)
        by_turn.setdefault(t, {})[p] = {
            "alive": _safe_float(row, "alive", 1.0),
            "cities": max(_safe_float(row, "cities"), 0.0),
            "population": max(_safe_float(row, "population"), 0.0),
            "production": max(_safe_float(row, "production"), 0.0),
            "techs": max(_safe_float(row, "techs"), 0.0),
            "science": max(_safe_float(row, "science"), 0.0),
            "military_might": max(_safe_float(row, "military_might"), 0.0),
            "happiness": _safe_float(row, "happiness", 0.0),
            "gold_raw": _safe_float(row, "gold", 0.0),
            "gpt_raw": _safe_float(row, "gold_per_turn", 0.0),
        }

    sorted_turns = sorted(by_turn.keys())
    if target_turn is None:
        eval_turn = sorted_turns[-1]
    else:
        le_turns = [t for t in sorted_turns if t <= int(target_turn)]
        eval_turn = le_turns[-1] if le_turns else sorted_turns[0]

    players = sorted(players_set)
    turn_rows = by_turn[eval_turn]
    alive_at_end = {p: (p in turn_rows and turn_rows[p]["alive"] > 0.5) for p in players}
    alive_players = [p for p in players if alive_at_end[p]]

    vts_valid, vts_raw, vts_leader = _compute_vts_raw_from_maps(
        final_rows=turn_rows,
        players=players,
        alive_at_end=alive_at_end,
        has_vts_cols=has_vts_cols,
        has_prod_col=has_prod_col,
        has_happiness_col=has_happiness_col,
        has_gold_col=has_gold_col,
        has_gpt_col=has_gpt_col,
    )
    return {
        "vts_valid": vts_valid,
        "vts_leader": vts_leader,
        "vts_raw": vts_raw,
        "turn": int(eval_turn),
        "players": players,
        "alive_players": alive_players,
    }


def parse_game_outcomes_v2(
    summary_csv: Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO],
    wars_csv: Optional[Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]] = None,
    events_csv: Optional[Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]] = None,
    use_vts_terminal: bool = True,
    stdout_txt: Optional[Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]] = None,
) -> GameOutcomeTableV2:
    """Parse summary.csv (+ optional wars.csv, events.csv) into 10D share-based potentials & R_win.

    All metrics are computed as relative SHARES across major civs in the game
    (never raw score farming!). On turn-limit truncated games with valid
    `science`/`techs`/`population`/`cities`/`military_might` columns, computes the
    Compounding Victory-Trajectory Score (VTS) to eliminate early-Wonder score inflation.
    """
    by_turn: Dict[int, Dict[int, Dict[str, float]]] = {}
    players_set = set()
    has_faith_col = False
    has_cs_col = False
    has_culture_col = False
    has_trade_col = False
    has_vts_cols = False
    has_prod_col = False
    true_winner_from_csv: int = -1

    with _open_csv_text(summary_csv) as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        has_faith_col = ("faith" in fields) or ("faith_per_turn" in fields)
        has_cs_col = ("cs_allies" in fields) or ("cs_friends" in fields) or ("cs_influence" in fields)
        has_culture_col = ("culture" in fields) or ("culture_per_turn" in fields)
        has_trade_col = "trade_routes" in fields
        has_vts_cols = all(
            col in fields for col in ("science", "techs", "population", "cities", "military_might")
        )
        has_prod_col = "production" in fields
        has_happiness_col = "happiness" in fields
        has_gold_col = "gold" in fields
        has_gpt_col = "gold_per_turn" in fields
        has_won_col = "won" in fields
        has_is_winner_col = "is_winner" in fields
        has_victory_col = "victory" in fields
        has_victory_type_col = "victory_type" in fields
        has_winner_col = "winner" in fields

        for row in reader:
            t = _safe_int(row, "turn")
            p = _safe_int(row, "player")
            players_set.add(p)
            if has_won_col and _safe_int(row, "won", 0) > 0:
                true_winner_from_csv = p
            elif has_is_winner_col and _safe_int(row, "is_winner", 0) > 0:
                true_winner_from_csv = p
            elif has_victory_col:
                v_raw = (row.get("victory") or "").strip().lower()
                if v_raw not in ("", "0", "false", "none", "no_victory", "-1"):
                    true_winner_from_csv = p
            elif has_victory_type_col:
                vt_raw = (row.get("victory_type") or "").strip().lower()
                if vt_raw not in ("", "0", "false", "none", "no_victory", "-1"):
                    true_winner_from_csv = p
            elif has_winner_col:
                w_val = _safe_int(row, "winner", -1)
                if w_val >= 0:
                    true_winner_from_csv = w_val
            by_turn.setdefault(t, {})[p] = {
                "alive": _safe_float(row, "alive", 1.0),
                "cities": _safe_float(row, "cities"),
                "population": _safe_float(row, "population"),
                "production": max(_safe_float(row, "production"), 0.0),
                "score": _safe_float(row, "score"),
                "techs": _safe_float(row, "techs"),
                "policies": _safe_float(row, "policies"),
                "gold": max(_safe_float(row, "gold"), 0.0),
                "gold_per_turn": max(_safe_float(row, "gold_per_turn"), 0.0),
                "gold_raw": _safe_float(row, "gold", 0.0),
                "gpt_raw": _safe_float(row, "gold_per_turn", 0.0),
                "happiness": _safe_float(row, "happiness", 0.0),
                "science": max(_safe_float(row, "science"), 0.0),
                "land": max(_safe_float(row, "land"), 0.0),
                "military_might": max(_safe_float(row, "military_might"), 0.0),
                "wonders": max(_safe_float(row, "wonders"), 0.0),
                "rec_land_units": max(_safe_float(row, "rec_land_units"), 0.0),
                "rec_naval_units": max(_safe_float(row, "rec_naval_units"), 0.0),
                "faith": max(_safe_float(row, "faith"), 0.0),
                "faith_per_turn": max(_safe_float(row, "faith_per_turn"), 0.0),
                "culture": max(_safe_float(row, "culture", _safe_float(row, "culture_per_turn")), 0.0),
                "trade_routes": max(_safe_float(row, "trade_routes"), 0.0),
                "cs_allies": max(_safe_float(row, "cs_allies"), 0.0),
                "cs_friends": max(_safe_float(row, "cs_friends"), 0.0),
                "cs_influence": max(_safe_float(row, "cs_influence"), 0.0),
            }

    if not by_turn:
        raise ValueError(f"Empty summary.csv: {summary_csv}")

    sorted_turns = sorted(by_turn.keys())
    max_turn = sorted_turns[-1]
    players = sorted(players_set)
    n_players = max(len(players), 1)
    uniform = 1.0 / n_players

    # 2. Read optional wars.csv: per-(turn, player) warscore & active war opponent counts
    warscore_sum: Dict[Tuple[int, int], float] = {}
    warscore_cnt: Dict[Tuple[int, int], int] = {}
    active_wars_at_turn: Dict[Tuple[int, int], int] = {}
    if _csv_source_available(wars_csv):
        with _open_csv_text(wars_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = _safe_int(row, "turn")
                pa = _safe_int(row, "a", -1)
                pb = _safe_int(row, "b", -1)
                ws_a = _safe_float(row, "a_warscore")
                ws_b = _safe_float(row, "b_warscore")
                if pa >= 0:
                    warscore_sum[(t, pa)] = warscore_sum.get((t, pa), 0.0) + ws_a
                    warscore_cnt[(t, pa)] = warscore_cnt.get((t, pa), 0) + 1
                    active_wars_at_turn[(t, pa)] = active_wars_at_turn.get((t, pa), 0) + 1
                if pb >= 0:
                    warscore_sum[(t, pb)] = warscore_sum.get((t, pb), 0.0) + ws_b
                    warscore_cnt[(t, pb)] = warscore_cnt.get((t, pb), 0) + 1
                    active_wars_at_turn[(t, pb)] = active_wars_at_turn.get((t, pb), 0) + 1

    # 3. Read optional events.csv: captures, losses, and opportunistic strikes/backstabs
    captures_by_player: Dict[int, List[int]] = {p: [] for p in players}
    losses_by_player: Dict[int, List[int]] = {p: [] for p in players}
    opportunistic_by_player: Dict[int, List[int]] = {p: [] for p in players}
    true_winner_from_events: int = -1
    if _csv_source_available(events_csv):
        with _open_csv_text(events_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                etype = (row.get("type") or "").strip().lower()
                t = _safe_int(row, "turn")
                pa = _safe_int(row, "a", -1)
                pb = _safe_int(row, "b", -1)
                if etype in ("victory", "win", "game_victory") and pa >= 0:
                    vic_id_ev: Optional[int] = None
                    raw_vid = row.get("victory_id")
                    if raw_vid is not None and str(raw_vid).strip() != "":
                        try:
                            vic_id_ev = int(str(raw_vid).strip())
                        except ValueError:
                            vic_id_ev = None
                    if vic_id_ev is None:
                        m_vid = _RE_VICTORY_ID.search(row.get("detail") or "")
                        if m_vid is not None:
                            try:
                                vic_id_ev = int(m_vid.group(1))
                            except ValueError:
                                vic_id_ev = None
                    # Exclude Time/Score (vic_id == 0) and non-victory/invalid (vic_id < 0)
                    if vic_id_ev is None or vic_id_ev > 0:
                        true_winner_from_events = pa
                elif etype == "capture":
                    if pa in captures_by_player:
                        captures_by_player[pa].append(t)
                    if pb in losses_by_player:
                        losses_by_player[pb].append(t)
                    # Opportunistic capture if target pb was fighting multiple wars or weaker
                    if pa in opportunistic_by_player:
                        target_wars = active_wars_at_turn.get((t, pb), 0)
                        if target_wars >= 2:
                            opportunistic_by_player[pa].append(t)
                elif etype in ("war", "war_declare", "backstab", "surprise_war"):
                    if (
                        pa in opportunistic_by_player
                        and pb in players
                        and (row.get("detail") or "").strip().lower() != "unknown_declarer"
                    ):
                        target_prev_wars = active_wars_at_turn.get((t - 1, pb), 0)
                        if etype in ("backstab", "surprise_war") or target_prev_wars >= 1:
                            opportunistic_by_player[pa].append(t)

    for p in players:
        captures_by_player[p].sort()
        losses_by_player[p].sort()
        opportunistic_by_player[p].sort()

    # 3b. Read optional stdout.txt: parse "game over on turn X: winning team Y, victory type Z"
    #     where vic_id > 0 (excluding vic_id == 0 Time/Score and vic_id < 0).
    true_winner_from_stdout: int = -1
    stdout_text = _read_stdout_text(stdout_txt)
    if stdout_text:
        for m_go in _RE_STDOUT_GAME_OVER.finditer(stdout_text):
            win_team = int(m_go.group(2))
            vic_id_out = int(m_go.group(3))
            if vic_id_out > 0 and win_team >= 0:
                true_winner_from_stdout = win_team

    # 4. Compute terminal R_win (distinguish true victory from turn-limit truncation)
    final_rows = by_turn[max_turn]
    alive_at_end: Dict[int, bool] = {
        p: (p in final_rows and final_rows[p]["alive"] > 0.5)
        for p in players
    }
    final_scores = {
        p: (final_rows[p]["score"] if alive_at_end[p] else 0.0)
        for p in players
    }
    total_final_score = sum(final_scores.values())
    alive_players = [p for p in players if alive_at_end[p]]
    score_leader = max(alive_players, key=lambda p: final_scores[p]) if alive_players else -1

    # Detect true victory from explicit summary/events/stdout victory signals or last-civ-standing
    true_winner = (
        true_winner_from_csv
        if true_winner_from_csv >= 0
        else (true_winner_from_events if true_winner_from_events >= 0 else true_winner_from_stdout)
    )
    if true_winner < 0 and len(alive_players) == 1 and len(players) > 1:
        true_winner = alive_players[0]
    true_victory = true_winner >= 0 and true_winner in players
    winner_p = true_winner if true_victory else score_leader

    def _compute_rank_map(keys: List[Tuple[int, float]]) -> Dict[int, float]:
        sorted_indices = sorted(range(n_players), key=lambda idx: keys[idx])
        out_rank: Dict[int, float] = {}
        if n_players <= 1:
            for p in players:
                out_rank[p] = 0.0
            return out_rank
        pos = 0
        while pos < n_players:
            end_pos = pos + 1
            while end_pos < n_players and keys[sorted_indices[end_pos]] == keys[sorted_indices[pos]]:
                end_pos += 1
            avg_idx = 0.5 * (pos + end_pos - 1)
            rk_val = 2.0 * (avg_idx / float(n_players - 1)) - 1.0
            for j in range(pos, end_pos):
                out_rank[players[sorted_indices[j]]] = float(rk_val)
            pos = end_pos
        return out_rank

    def _center_and_bound(raw_map: Dict[int, float]) -> Dict[int, float]:
        out_map = dict(raw_map)
        mean_val = sum(out_map.values()) / n_players
        for p in players:
            out_map[p] -= mean_val
        # Guarantee zero-sum mean=0 strictly inside [-1.25, +1.35] (zero HL-Gauss saturation clipping)
        max_pos = max(out_map.values()) if out_map else 0.0
        min_neg = min(out_map.values()) if out_map else 0.0
        scale = 1.0
        if max_pos > 1.35:
            scale = min(scale, 1.35 / max_pos)
        if min_neg < -1.25:
            scale = min(scale, 1.25 / (-min_neg))
        if scale < 1.0:
            for p in players:
                out_map[p] = float(out_map[p] * scale)
        return out_map

    # 4a. Legacy raw-score terminal R_win (always computed as fallback & for true victories)
    order_keys = [(1 if alive_at_end[p] else 0, float(final_scores[p])) for p in players]
    r_rank = _compute_rank_map(order_keys)

    terminal_r_win_score: Dict[int, float] = {}
    for p in players:
        if not alive_at_end[p]:
            terminal_r_win_score[p] = -0.65 if true_victory else -1.0
        else:
            share = final_scores[p] / total_final_score if total_final_score > 1e-6 else uniform
            rel = max(-1.0, min(1.5, (share - uniform) / max(uniform, 1e-6)))
            if true_victory:
                # True victory: clean rank + score-share + victory separation strictly inside [-1.25, +1.35]
                win_bonus = 0.85 if p == true_winner else -0.15
                terminal_r_win_score[p] = float(0.25 * rel + 0.15 * r_rank[p] + win_bonus)
            else:
                # Turn-limit truncation: rank-margin + score-share + small leader bonus
                leader_bonus = 0.15 if p == score_leader else 0.0
                terminal_r_win_score[p] = float(0.45 * rel + 0.35 * r_rank[p] + leader_bonus)

    terminal_r_win_score = _center_and_bound(terminal_r_win_score)

    # 4b. Wave 9A Solvency-Gated, Deity-Breaker VTS at terminal turn T:
    # Eliminates raw Civ 5 Wonder score inflation, culture distraction on T200, and the
    # binary happiness < 0 cliff (smooth penalty ONLY below -4):
    #   VTS_p(T) = 0.24*s_sci + 0.10*s_tech + 0.15*s_prod + 0.15*s_pop
    #            + 0.18*s_cities + 0.18*s_mil - solvency_penalty
    #   (gracefully renormalizing weights if `production` is absent/zero, subtracting
    #    0.20*min(1, max(0, (-4 - happiness)/10)) and 0.20 if gold <= 0 and gpt < 0).
    vts_valid, terminal_vts_raw, vts_leader = _compute_vts_raw_from_maps(
        final_rows=final_rows,
        players=players,
        alive_at_end=alive_at_end,
        has_vts_cols=has_vts_cols,
        has_prod_col=has_prod_col,
        has_happiness_col=has_happiness_col,
        has_gold_col=has_gold_col,
        has_gpt_col=has_gpt_col,
    )
    terminal_r_win_vts: Dict[int, float] = {}
    if vts_valid:
        vts_order_keys = [
            (1 if alive_at_end[p] else 0, float(terminal_vts_raw[p]) if alive_at_end[p] else -1e9)
            for p in players
        ]
        r_rank_vts = _compute_rank_map(vts_order_keys)

        for p in players:
            if not alive_at_end[p]:
                terminal_r_win_vts[p] = -0.65 if true_victory else -1.0
            else:
                rel_vts = max(-1.0, min(1.5, float(terminal_vts_raw[p])))
                if true_victory:
                    win_bonus = 0.85 if p == true_winner else -0.15
                    terminal_r_win_vts[p] = float(0.25 * rel_vts + 0.15 * r_rank_vts[p] + win_bonus)
                else:
                    leader_bonus = 0.15 if p == vts_leader else 0.0
                    terminal_r_win_vts[p] = float(0.45 * rel_vts + 0.35 * r_rank_vts[p] + leader_bonus)

        terminal_r_win_vts = _center_and_bound(terminal_r_win_vts)

    if not terminal_r_win_vts:
        terminal_r_win_vts = dict(terminal_r_win_score)

    if (not true_victory) and use_vts_terminal and vts_valid:
        terminal_r_win = dict(terminal_r_win_vts)
    else:
        terminal_r_win = dict(terminal_r_win_score)

    # Align winner_player with terminal_r_win (PFSP / Ladder / Fair-Health match VTS!)
    winner_p = true_winner if true_victory else (vts_leader if (use_vts_terminal and vts_valid) else score_leader)

    # 5. Compute per-turn 10D share-based potential Phi(p, t) for each player
    # Matches Z_DIMS_V2:
    #  0: aggression, 1: science, 2: naval, 3: wide_expansion, 4: diplomacy_gold,
    #  5: wonder_culture, 6: backstab_opportunism, 7: defensive_fortress,
    #  8: religion_faith, 9: city_state_patronage
    potentials: Dict[int, Dict[int, np.ndarray]] = {p: {} for p in players}
    city_potentials: Dict[int, Dict[int, float]] = {p: {} for p in players}
    city_cap_potentials: Dict[int, Dict[int, float]] = {p: {} for p in players}
    city_loss_potentials: Dict[int, Dict[int, float]] = {p: {} for p in players}
    gpt_centered: Dict[int, Dict[int, float]] = {p: {} for p in players}
    econ_share: Dict[int, Dict[int, float]] = {p: {} for p in players}
    alive_by_turn: Dict[int, Dict[int, bool]] = {p: {} for p in players}
    last_alive_turn: Dict[int, int] = {p: 0 for p in players}
    peak_cities: Dict[int, float] = {p: 0.0 for p in players}
    cap_ptr: Dict[int, int] = {p: 0 for p in players}
    loss_ptr: Dict[int, int] = {p: 0 for p in players}
    opp_ptr: Dict[int, int] = {p: 0 for p in players}

    def _centered_share(vals: Dict[int, float], p: int) -> float:
        tot = sum(vals.values())
        if tot <= 1e-6:
            return 0.0
        return float((vals[p] / tot - uniform) / max(uniform, 1e-6))

    def _zero_sum_share(
        vals: Dict[int, float],
        p: int,
        alive_map: Dict[int, bool],
        n_alive_t: int,
    ) -> float:
        if (not alive_map.get(p, False)) or n_alive_t <= 0:
            return 0.0
        tot = sum(vals[q] for q in players if alive_map.get(q, False))
        if tot <= 1e-6:
            return 0.0
        return float(vals[p] / tot - (1.0 / float(n_alive_t)))

    for t in sorted_turns:
        t_rows = by_turn[t]
        alive_at_t: Dict[int, bool] = {
            p: (p in t_rows and t_rows[p].get("alive", 1.0) > 0.5) for p in players
        }
        n_alive_t = sum(1 for v in alive_at_t.values() if v)
        for p in players:
            alive_by_turn[p][t] = alive_at_t[p]
            if alive_at_t[p]:
                last_alive_turn[p] = int(t)
            for ptr_map, ev_map in (
                (cap_ptr, captures_by_player),
                (loss_ptr, losses_by_player),
                (opp_ptr, opportunistic_by_player),
            ):
                evs = ev_map[p]
                idx = ptr_map[p]
                while idx < len(evs) and evs[idx] <= t:
                    idx += 1
                ptr_map[p] = idx

        mil_map = {p: t_rows.get(p, {}).get("military_might", 0.0) for p in players}
        sci_map = {p: t_rows.get(p, {}).get("science", 0.0) for p in players}
        tech_map = {p: t_rows.get(p, {}).get("techs", 0.0) for p in players}
        naval_map = {p: t_rows.get(p, {}).get("rec_naval_units", 0.0) for p in players}
        cities_map = {p: t_rows.get(p, {}).get("cities", 0.0) for p in players}
        pop_map = {p: t_rows.get(p, {}).get("population", 0.0) for p in players}
        prod_map = {p: t_rows.get(p, {}).get("production", 0.0) for p in players}
        prod_or_cities_map = (
            prod_map if (has_prod_col and sum(prod_map.values()) > 1e-6) else cities_map
        )
        land_map = {p: t_rows.get(p, {}).get("land", 0.0) for p in players}
        gold_map = {p: t_rows.get(p, {}).get("gold", 0.0) for p in players}
        gpt_map = {p: t_rows.get(p, {}).get("gold_per_turn", 0.0) for p in players}
        wonders_map = {p: t_rows.get(p, {}).get("wonders", 0.0) for p in players}
        policies_map = {p: t_rows.get(p, {}).get("policies", 0.0) for p in players}
        culture_map = {p: t_rows.get(p, {}).get("culture", 0.0) for p in players}
        trade_map = {p: t_rows.get(p, {}).get("trade_routes", 0.0) for p in players}
        faith_map = {
            p: t_rows.get(p, {}).get("faith", 0.0) + 5.0 * t_rows.get(p, {}).get("faith_per_turn", 0.0)
            for p in players
        }
        cs_map = {
            p: (
                2.0 * t_rows.get(p, {}).get("cs_allies", 0.0)
                + t_rows.get(p, {}).get("cs_friends", 0.0)
                + 0.02 * t_rows.get(p, {}).get("cs_influence", 0.0)
            )
            for p in players
        }
        cap_map = {p: float(cap_ptr[p]) for p in players}
        opp_map = {p: float(opp_ptr[p]) for p in players}
        tall_map = {
            p: pop_map[p] / math.sqrt(max(cities_map[p], 1.0))
            if t_rows.get(p, {}).get("alive", 1.0) > 0.5
            else 0.0
            for p in players
        }

        for p in players:
            row = t_rows.get(p, {})
            alive = row.get("alive", 1.0) > 0.5
            ws_cnt = warscore_cnt.get((t, p), 0)
            ws_val = math.tanh((warscore_sum.get((t, p), 0.0) / ws_cnt) / 50.0) if ws_cnt > 0 else 0.0
            ws_pos = max(ws_val, 0.0)

            rec_land = row.get("rec_land_units", 0.0)
            rec_naval = row.get("rec_naval_units", 0.0)
            naval_ratio = rec_naval / max(rec_land + rec_naval, 1.0)
            coastal_cap = cap_ptr[p] * (1.0 if naval_ratio >= 0.15 else 0.0)

            # 4: diplomacy_gold
            if has_trade_col:
                diplo_gold = (
                    0.45 * _centered_share(gpt_map, p)
                    + 0.35 * _centered_share(gold_map, p)
                    + 0.20 * _centered_share(trade_map, p)
                )
            else:
                diplo_gold = 0.55 * _centered_share(gpt_map, p) + 0.45 * _centered_share(gold_map, p)

            # 5: wonder_culture (policy + culture driven, capped wonder share to avoid suicidal T50 wonder spam)
            if has_culture_col:
                wonder_cult = (
                    0.25 * _centered_share(wonders_map, p)
                    + 0.45 * _centered_share(policies_map, p)
                    + 0.30 * _centered_share(culture_map, p)
                )
            else:
                wonder_cult = 0.25 * _centered_share(wonders_map, p) + 0.75 * _centered_share(policies_map, p)

            # 6: backstab_opportunism (opportunistic strikes + efficient captures + positive warscore)
            opp_signal = (
                0.45 * _centered_share(opp_map, p)
                + 0.30 * _centered_share(cap_map, p)
                + 0.25 * ws_pos
            )

            # 7: defensive_fortress (tall pop/city + zero city losses + defensive resilience)
            zero_loss_bonus = (0.5 - math.tanh(float(loss_ptr[p]))) if alive else -1.0
            def_signal = (
                0.45 * _centered_share(tall_map, p)
                + 0.35 * zero_loss_bonus
                + 0.20 * (0.5 * _centered_share(mil_map, p) + 0.5 * ws_pos)
            )

            # 8: religion_faith
            if has_faith_col:
                faith_signal = _centered_share(faith_map, p)
            else:
                faith_signal = 0.50 * _centered_share(wonders_map, p) + 0.50 * _centered_share(policies_map, p)

            # 9: city_state_patronage
            if has_cs_col:
                cs_signal = 0.70 * _centered_share(cs_map, p) + 0.30 * _centered_share(gpt_map, p)
            else:
                cs_signal = 0.60 * _centered_share(gpt_map, p) + 0.40 * _centered_share(policies_map, p)

            phi = np.array(
                [
                    # 0: aggression
                    0.50 * _centered_share(mil_map, p)
                    + 0.30 * _centered_share(cap_map, p)
                    + 0.20 * ws_val,
                    # 1: science
                    0.50 * _centered_share(sci_map, p) + 0.50 * _centered_share(tech_map, p),
                    # 2: naval
                    0.50 * (naval_ratio - 0.15)
                    + 0.35 * _centered_share(naval_map, p)
                    + 0.15 * math.tanh(coastal_cap / 2.0),
                    # 3: wide_expansion
                    0.40 * _centered_share(cities_map, p)
                    + 0.35 * _centered_share(pop_map, p)
                    + 0.25 * _centered_share(land_map, p),
                    # 4: diplomacy_gold
                    diplo_gold,
                    # 5: wonder_culture
                    wonder_cult,
                    # 6: backstab_opportunism
                    opp_signal,
                    # 7: defensive_fortress
                    def_signal,
                    # 8: religion_faith
                    faith_signal,
                    # 9: city_state_patronage
                    cs_signal,
                ],
                dtype=np.float32,
            )
            potentials[p][t] = np.clip(phi, -2.0, 2.0)
            gpt_centered[p][t] = _centered_share(gpt_map, p)
            econ_share[p][t] = float(
                0.35 * _zero_sum_share(sci_map, p, alive_at_t, n_alive_t)
                + 0.20 * _zero_sum_share(pop_map, p, alive_at_t, n_alive_t)
                + 0.25 * _zero_sum_share(prod_or_cities_map, p, alive_at_t, n_alive_t)
                + 0.20 * _zero_sum_share(mil_map, p, alive_at_t, n_alive_t)
            )
            # Net city preservation & capture potential:
            # use net city loss max(0, peak_cities - cur_cities) so recapturing a flipped
            # border city recovers the penalty (Warmonger attenuation applied in compute_decomposed_returns_v2).
            cur_cities = cities_map[p] if alive else 0.0
            if alive and cur_cities > peak_cities[p]:
                peak_cities[p] = cur_cities
            net_city_loss = max(0.0, peak_cities[p] - cur_cities)
            cap_term = 0.25 * math.tanh(float(cap_ptr[p]) / 2.0)
            loss_term = 0.65 * math.tanh(net_city_loss / 1.5)
            city_cap_potentials[p][t] = float(cap_term)
            city_loss_potentials[p][t] = float(loss_term)
            city_phi = cap_term - loss_term
            if not alive:
                city_phi = min(city_phi, -0.75)
            city_potentials[p][t] = float(max(-1.0, min(0.5, city_phi)))

    return GameOutcomeTableV2(
        max_turn=max_turn,
        players=players,
        terminal_r_win=terminal_r_win,
        potentials=potentials,
        sorted_turns=sorted_turns,
        true_victory=true_victory,
        winner_player=winner_p,
        alive_at_end=alive_at_end,
        cities_captured={p: len(captures_by_player[p]) for p in players},
        cities_lost={p: len(losses_by_player[p]) for p in players},
        city_potentials=city_potentials,
        city_cap_potentials=city_cap_potentials,
        city_loss_potentials=city_loss_potentials,
        has_faith_col=has_faith_col,
        has_cs_col=has_cs_col,
        has_culture_col=has_culture_col,
        gpt_centered=gpt_centered,
        econ_share=econ_share,
        terminal_r_win_score=terminal_r_win_score,
        terminal_r_win_vts=terminal_r_win_vts,
        terminal_vts_raw=terminal_vts_raw,
        vts_valid=vts_valid,
        vts_leader=vts_leader,
        last_alive_turn=last_alive_turn,
        alive_by_turn=alive_by_turn,
    )


def _nearest_turn_value(
    val_map: Dict[int, float],
    sorted_turns: Sequence[int],
    target_turn: int,
) -> float:
    """Return `val_map[t]` at `target_turn` if present, else at the nearest recorded turn."""
    if target_turn in val_map:
        return float(val_map[target_turn])
    if not sorted_turns:
        return 0.0
    lo, hi = 0, len(sorted_turns) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_turns[mid] < target_turn:
            lo = mid + 1
        else:
            hi = mid
    best_t = sorted_turns[lo]
    if lo > 0:
        prev_t = sorted_turns[lo - 1]
        if abs(target_turn - prev_t) <= abs(best_t - target_turn):
            best_t = prev_t
    return float(val_map.get(best_t, 0.0))


def _soft_clamp_alive_asym(vts_raw: float) -> float:
    """C^1 smooth monotone map of `terminal_vts_raw` into `(-0.95, +1.20)` for alive asymmetric civs.

    Linear (slope 1.0) across `[-0.60, +0.85]` with smooth `0.35`-width `tanh` knees so:
      - Alive finishes stay strictly above eliminated civs (`[-1.20, -1.05]`), even at `vts_raw <= -1.40`.
      - Struggling Immortal/Deity civs with `vts_raw <= -1.0` keep nonzero gradient (no flat `-1.0` cliff).
      - Adding `leader_bonus = +0.15` stays strictly `<= +1.35` (zero HL-Gauss saturation).
    """
    x = float(vts_raw)
    if x < -0.60:
        return float(-0.60 - 0.35 * math.tanh((-0.60 - x) / 0.35))
    if x > 0.85:
        return float(0.85 + 0.35 * math.tanh((x - 0.85) / 0.35))
    return x


_V_TRUE_ADJUDICATOR_CACHE: Dict[str, Any] = {}


def _resolve_v_true_weights(v_true_weights: Any) -> Any:
    """Resolve an `AdjudicatorWeightsNP` or cached `.npz` path without importing PyTorch."""
    if v_true_weights is None:
        return None
    if isinstance(v_true_weights, (str, Path)):
        key = str(Path(v_true_weights).resolve())
        cached = _V_TRUE_ADJUDICATOR_CACHE.get(key)
        if cached is None:
            from civ_ai.civ5.models.true_value_adjudicator import load_adjudicator_npz

            cached = load_adjudicator_npz(key)
            _V_TRUE_ADJUDICATOR_CACHE[key] = cached
        return cached
    return v_true_weights


def compute_effective_terminal_r_win(
    outcomes: GameOutcomeTableV2,
    is_asymmetric: bool = False,
    use_vts_terminal: bool = True,
    v_true_weights: Optional[Any] = None,
    summary_csv: Optional[Any] = None,
    wars_csv: Optional[Any] = None,
    events_csv: Optional[Any] = None,
    victory_focus: bool = False,
) -> Dict[int, float]:
    """Single-source-of-truth terminal `r_win` map shared by Major and all specialist brains.

    When `v_true_weights` is provided on a turn-limit truncated game (`not outcomes.true_victory`)
    with `summary_csv` available:
      - Extracts `[N_civs, 84]` features via `extract_adjudicator_features(...)`, computes
        pure-NumPy win probabilities via `predict_win_probs_np(...)`, and maps to terminal
        rewards via `score_to_terminal_reward_np(..., is_asymmetric=is_asymmetric)` (<0.1 ms, zero Torch),
        while preserving the strictly survival-monotone death penalty
        `-1.20 + 0.15 * (t_death / max_turn)` for eliminated players on asymmetric games!

    When `is_asymmetric=True` (`hard_scenario`, `boss_raid`):
      - Eliminated civs (`not alive_at_end[pid]`) short-circuit BEFORE any other math to a
        strictly survival-monotone death penalty:
          `-1.20 + 0.15 * (t_death / max(1, max_turn))` in `[-1.20, -1.05]`,
        strictly below EVERY alive finish.
      - Alive civs on turn-limit games receive smooth continuous VTS in `(-0.95, +1.20)`
        (zero anti-early-macro `-e_ref` catchup penalty, nonzero gradient for `vts_raw <= -1.0`)
        plus `leader_bonus = +0.15` when `pid == vts_leader` (bounded inside `[-0.95, +1.35]`).
    """
    max_turn_denom = max(1, int(outcomes.max_turn))
    if v_true_weights is not None and (not outcomes.true_victory) and summary_csv is not None and outcomes.players:
        from civ_ai.civ5.models.true_value_adjudicator import (
            extract_adjudicator_features,
            predict_win_probs_np,
            score_to_terminal_reward_np,
        )

        w_np = _resolve_v_true_weights(v_true_weights)
        plist = list(outcomes.players)
        feats = extract_adjudicator_features(
            summary_rows=summary_csv,
            wars_rows=wars_csv,
            events_rows=events_csv,
            target_turn=int(outcomes.max_turn),
            players=plist,
        )
        alive_mask = np.array(
            [
                bool(outcomes.alive_at_end.get(p, True)) if outcomes.alive_at_end else bool(feats[i, 0] > 0.5)
                for i, p in enumerate(plist)
            ],
            dtype=bool,
        )
        probs = predict_win_probs_np(w_np, feats, alive_mask=alive_mask)
        rewards = score_to_terminal_reward_np(probs, alive_mask=alive_mask, is_asymmetric=is_asymmetric)
        eff_vt: Dict[int, float] = {}
        for i, pid in enumerate(plist):
            if is_asymmetric and (not bool(alive_mask[i])):
                t_death = max(0, min(max_turn_denom, int(outcomes.last_alive_turn.get(pid, 0))))
                term_w = float(-1.20 + 0.15 * (float(t_death) / float(max_turn_denom)))
            else:
                term_w = float(rewards[i])
            eff_vt[int(pid)] = term_w
        return eff_vt

    eff: Dict[int, float] = {}
    for pid in outcomes.players:
        if outcomes.true_victory:
            term_w = float(outcomes.terminal_r_win.get(pid, 0.0))
        elif use_vts_terminal and outcomes.vts_valid and outcomes.terminal_r_win_vts:
            term_w = float(outcomes.terminal_r_win_vts.get(pid, outcomes.terminal_r_win.get(pid, 0.0)))
        elif (not use_vts_terminal) and outcomes.terminal_r_win_score:
            term_w = float(outcomes.terminal_r_win_score.get(pid, outcomes.terminal_r_win.get(pid, 0.0)))
        else:
            term_w = float(outcomes.terminal_r_win.get(pid, 0.0))

        is_alive = outcomes.alive_at_end.get(pid, True) if outcomes.alive_at_end else True
        if is_asymmetric and (not is_alive):
            # P0-1: Strictly survival-monotone death penalty in [-1.20, -1.05], strictly below alive!
            t_death = max(0, min(max_turn_denom, int(outcomes.last_alive_turn.get(pid, 0))))
            term_w = float(-1.20 + 0.15 * (float(t_death) / float(max_turn_denom)))
        elif is_asymmetric and (not outcomes.true_victory):
            # P0-2 & P1-4: Smooth continuous alive reward strictly in [-0.95, +1.20] + leader_bonus (+0.15)
            if use_vts_terminal and outcomes.vts_valid and outcomes.terminal_vts_raw:
                vts_raw = float(outcomes.terminal_vts_raw.get(pid, 0.0))
                base_asym = _soft_clamp_alive_asym(vts_raw)
                leader_bonus = 0.15 if (outcomes.vts_leader >= 0 and pid == outcomes.vts_leader) else 0.0
                term_w = float(max(-0.95, min(1.35, base_asym + leader_bonus)))
            else:
                base_asym = _soft_clamp_alive_asym(term_w)
                leader_bonus = 0.15 if (outcomes.winner_player >= 0 and pid == outcomes.winner_player) else 0.0
                term_w = float(max(-0.95, min(1.35, base_asym + leader_bonus)))

        if victory_focus:
            if outcomes.true_victory:
                if outcomes.winner_player >= 0 and pid == outcomes.winner_player:
                    term_w = 1.25
                elif is_alive:
                    term_w = -0.50
                else:
                    t_death = max(0, min(max_turn_denom, int(outcomes.last_alive_turn.get(pid, 0))))
                    term_w = float(-1.20 + 0.15 * (float(t_death) / float(max_turn_denom)))
            elif is_alive:
                # External turn-limit cutoff: keep attenuated VTS tiebreak so true victories dominate
                term_w = float(0.35 * term_w)
            elif not is_asymmetric:
                t_death = max(0, min(max_turn_denom, int(outcomes.last_alive_turn.get(pid, 0))))
                term_w = float(-1.20 + 0.15 * (float(t_death) / float(max_turn_denom)))

        eff[int(pid)] = float(term_w)
    return eff


def compute_decomposed_returns_v2(
    traj: TrajBatchV2,
    outcomes: GameOutcomeTableV2,
    gamma: float = 0.9990,
    gamma_win: Optional[float] = None,
    gamma_shape: float = 0.992,
    use_vts_terminal: bool = True,
    is_asymmetric: bool = False,
    v_true_weights: Optional[Any] = None,
    summary_csv: Optional[Any] = None,
    wars_csv: Optional[Any] = None,
    events_csv: Optional[Any] = None,
    victory_focus: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-step discounted (R_win, R_shape) for every decision in `traj`.

    Wave 6/8:
      - `r_win` uses long-horizon `gamma_win` (default 0.9990, or explicit `gamma`/`gamma_win`)
        so Turn 1-80 opening decisions retain strong terminal credit.
      - On turn-limit truncated games (`not outcomes.true_victory`), uses the Compounding
        Victory-Trajectory Score (`VTS`) terminal reward when `use_vts_terminal=True` and
        `outcomes.vts_valid` (falling back cleanly to raw `score` if any column is missing/zero).
      - On asymmetric games (`is_asymmetric=True`, e.g. `hard_scenario`/`boss_raid`), delegates to
        `compute_effective_terminal_r_win` (survival-monotone death penalty in `[-1.20, -1.05]`
        discounted relative to `last_alive_turn`, smooth continuous alive VTS in `(-0.95, +1.20)`
        without `-e_ref` catchup penalty, plus `+0.15` leader bonus).
      - `r_shape` uses clean non-flipping critic-predictable style return:
        `G_s(t) = 0.70 * (gamma_s ** (T - t)) * Phi(p, T) + 0.30 * Phi_bar(p, t->T)` (`gamma_s = 0.992`),
        where `Phi_bar(p, t->T)` is the exact `gamma_s`-discounted moving average of `Phi(p, u)` over `u = t..T`.
    """
    n = len(traj)
    r_win = np.zeros(n, dtype=np.float32)
    r_shape = np.zeros(n, dtype=np.float32)
    if n == 0:
        return r_win, r_shape

    gw = float(gamma_win if gamma_win is not None else gamma)
    gs = float(gamma_shape)
    max_turn = outcomes.max_turn
    zero_phi = np.zeros(D_Z, dtype=np.float32)
    sorted_turns = outcomes.sorted_turns

    # Extract per-(player, turn) live empire signals directly from traj.s (vectorized NumPy):
    #   s[:, 5]  = log1p(cultPT) / 6.0
    #   s[:, 6]  = log1p(faithPT) / 5.0
    #   s[:, 25] = csAllies / 6.0
    #   s[:, 26] = relCities / 12.0
    #   s[:, 27] = navalRatio (actual navalCombatUnits / totalCombatUnits)
    live_5 = np.empty((n, 5), dtype=np.float64)
    live_5[:, 0] = np.expm1(np.clip(traj.s[:, 5].astype(np.float64), 0.0, 2.0) * 6.0)
    live_5[:, 1] = np.expm1(np.clip(traj.s[:, 6].astype(np.float64), 0.0, 2.0) * 5.0)
    live_5[:, 2] = np.clip(traj.s[:, 25].astype(np.float64), 0.0, 2.0) * 6.0
    live_5[:, 3] = np.clip(traj.s[:, 26].astype(np.float64), 0.0, 2.0) * 12.0
    live_5[:, 4] = np.clip(traj.s[:, 27].astype(np.float64), 0.0, 1.0)

    live_turns_by_p: Dict[int, List[int]] = {}
    live_vals_by_p: Dict[int, Dict[int, Tuple[float, float, float, float, float]]] = {}
    uniq_pids_np = np.unique(traj.player_id)
    p_indices_map: Dict[int, np.ndarray] = {}
    for pid_np in uniq_pids_np:
        pid_k = int(pid_np)
        p_idx = np.flatnonzero(traj.player_id == pid_k)
        p_indices_map[pid_k] = p_idx
        p_turns = traj.turn[p_idx]
        u_turns, inv_idx, counts = np.unique(p_turns, return_inverse=True, return_counts=True)
        sums = np.zeros((u_turns.shape[0], 5), dtype=np.float64)
        np.add.at(sums, inv_idx, live_5[p_idx])
        means = sums / counts[:, None]
        u_turns_list = [int(t_k) for t_k in u_turns.tolist()]
        live_turns_by_p[pid_k] = u_turns_list
        live_vals_by_p[pid_k] = {
            t_k: (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
            for t_k, row in zip(u_turns_list, means.tolist())
        }
    live_players = sorted(live_turns_by_p.keys())

    def _live_at(pid: int, turn: int) -> Tuple[float, float, float, float, float]:
        t_list = live_turns_by_p.get(pid)
        if not t_list:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        if turn > t_list[-1] and outcomes.alive_at_end and not outcomes.alive_at_end.get(pid, True):
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        v_map = live_vals_by_p[pid]
        if turn in v_map:
            return v_map[turn]
        lo, hi = 0, len(t_list) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if t_list[mid] <= turn:
                lo = mid
            else:
                hi = mid - 1
        return v_map[t_list[lo]]

    def _gpt_at(pid: int, turn: int) -> float:
        g_map = outcomes.gpt_centered.get(pid)
        if not g_map:
            return 0.0
        if turn in g_map:
            return float(g_map[turn])
        lo, hi = 0, len(sorted_turns) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sorted_turns[mid] <= turn:
                lo = mid
            else:
                hi = mid - 1
        return float(g_map.get(sorted_turns[lo], 0.0))

    def _live_centered(vals: Dict[int, float], pid: int) -> float:
        tot = sum(vals.values())
        if tot <= 1e-6 or not vals:
            return 0.0
        u = 1.0 / float(len(vals))
        return float((vals[pid] / tot - u) / max(u, 1e-6))

    phi_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _phi_at(pid: int, turn: int) -> np.ndarray:
        cache_key = (pid, turn)
        cached = phi_cache.get(cache_key)
        if cached is not None:
            return cached
        p_map = outcomes.potentials.get(pid)
        if not p_map:
            base = zero_phi
        elif turn in p_map:
            base = p_map[turn]
        else:
            lo, hi = 0, len(sorted_turns) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if sorted_turns[mid] <= turn:
                    lo = mid
                else:
                    hi = mid - 1
            base = p_map.get(sorted_turns[lo], zero_phi)

        if pid not in live_vals_by_p:
            phi_cache[cache_key] = base
            return base

        phi = base.astype(np.float32, copy=True)
        n_lp = len(live_players)
        if n_lp >= 2:
            cult_m: Dict[int, float] = {}
            faith_m: Dict[int, float] = {}
            cs_m: Dict[int, float] = {}
            rel_m: Dict[int, float] = {}
            nav_m: Dict[int, float] = {}
            for q in live_players:
                cq, fq, csq, rq, nq = _live_at(q, turn)
                cult_m[q] = cq
                faith_m[q] = fq
                cs_m[q] = csq
                rel_m[q] = rq
                nav_m[q] = nq

            # phi[2] (naval): actual navalRatio centered across players instead of VP's rec_naval_units
            phi[2] = _live_centered(nav_m, pid)
            # phi[5] (wonder_culture): enrich with live cultPT when summary.csv lacks culture
            if not outcomes.has_culture_col:
                phi[5] = 0.75 * float(phi[5]) + 0.25 * _live_centered(cult_m, pid)
            # phi[8] (religion_faith): live faithPT + relCities (distinct from phi[5] wonder_culture)
            if not outcomes.has_faith_col:
                faith_c = _live_centered(faith_m, pid)
                if sum(rel_m.values()) > 1e-6:
                    phi[8] = 0.55 * faith_c + 0.45 * _live_centered(rel_m, pid)
                else:
                    phi[8] = faith_c
            # phi[9] (city_state_patronage): live csAllies + gpt
            if not outcomes.has_cs_col:
                phi[9] = 0.70 * _live_centered(cs_m, pid) + 0.30 * _gpt_at(pid, turn)
        else:
            cp, fp, csp, rp, np_v = _live_at(pid, turn)
            phi[2] = float(np_v - 0.15)
            if not outcomes.has_culture_col:
                phi[5] = 0.75 * float(phi[5]) + 0.25 * math.tanh(cp / 50.0)
            if not outcomes.has_faith_col:
                phi[8] = 0.55 * math.tanh(fp / 30.0) + 0.45 * math.tanh(rp / 8.0)
            if not outcomes.has_cs_col:
                phi[9] = 0.70 * math.tanh(csp / 3.0) + 0.30 * _gpt_at(pid, turn)

        out = np.clip(phi, -2.0, 2.0).astype(np.float32, copy=False)
        phi_cache[cache_key] = out
        return out

    def _city_phi_at(pid: int, turn: int, z_agg: float) -> float:
        cap_map = outcomes.city_cap_potentials.get(pid)
        loss_map = outcomes.city_loss_potentials.get(pid)
        if cap_map and loss_map:
            if turn in cap_map:
                t_key = turn
            else:
                lo, hi = 0, len(sorted_turns) - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if sorted_turns[mid] <= turn:
                        lo = mid
                    else:
                        hi = mid - 1
                t_key = sorted_turns[lo]
            cap_v = float(cap_map.get(t_key, 0.0))
            loss_v = float(loss_map.get(t_key, 0.0))
            atten = 1.0 - 0.35 * max(0.0, min(1.0, float(z_agg)))
            val = cap_v - atten * loss_v
            p_alive_map = outcomes.alive_by_turn.get(pid)
            if p_alive_map and t_key in p_alive_map:
                is_alive_t = bool(p_alive_map[t_key])
            elif t_key == max_turn and outcomes.alive_at_end:
                is_alive_t = bool(outcomes.alive_at_end.get(pid, True))
            else:
                is_alive_t = True
            if not is_alive_t:
                val = min(val, -0.75)
            return float(max(-1.0, min(0.5, val)))
        c_map = outcomes.city_potentials.get(pid)
        if not c_map:
            return 0.0
        if turn in c_map:
            return float(c_map[turn])
        lo, hi = 0, len(sorted_turns) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sorted_turns[mid] <= turn:
                lo = mid
            else:
                hi = mid - 1
        return float(c_map.get(sorted_turns[lo], 0.0))

    # Build sorted grid of all change-point turns <= max_turn for exact O(|grid|) discounted moving average
    grid_set = {int(t) for t in sorted_turns if int(t) <= max_turn}
    for t_val in np.unique(traj.turn):
        tv = int(t_val)
        if tv <= max_turn:
            grid_set.add(tv)
    for t_list in live_turns_by_p.values():
        for tv in t_list:
            if int(tv) <= max_turn:
                grid_set.add(int(tv))
    grid_set.add(int(max_turn))
    grid_turns = sorted(grid_set)
    grid_pos = {tv: idx for idx, tv in enumerate(grid_turns)}

    # Cache (phi_T, phi_bar_by_grid_idx) per (player_id, z_bytes) for fast exact reverse-scan lookup
    phi_series_cache: Dict[Tuple[int, bytes], Tuple[float, np.ndarray]] = {}

    def _get_phi_series(pid: int, z_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        z_arr = np.asarray(z_vec, dtype=np.float32)
        key = (pid, z_arr.tobytes())
        cached = phi_series_cache.get(key)
        if cached is not None:
            return cached
        z_agg = float(z_arr[0])
        m_len = len(grid_turns)
        vals = np.empty(m_len, dtype=np.float64)
        for j, u in enumerate(grid_turns):
            v_u = float(np.dot(z_arr, _phi_at(pid, u))) + _city_phi_at(pid, u, z_agg)
            if not math.isfinite(v_u):
                v_u = 0.0
            vals[j] = v_u
        phi_bar = np.empty(m_len, dtype=np.float64)
        # Exact gamma_s-discounted moving average over integer turns u = t..max_turn
        # (piecewise-constant on [grid_turns[j], grid_turns[j+1] - 1], terminal point at max_turn)
        num = vals[-1]
        den = 1.0
        phi_bar[-1] = num / den
        one_minus_gs = 1.0 - gs
        for j in range(m_len - 2, -1, -1):
            span = grid_turns[j + 1] - grid_turns[j]
            if span <= 0:
                phi_bar[j] = phi_bar[j + 1]
                continue
            gs_pow = gs ** span
            w_sum = ((1.0 - gs_pow) / one_minus_gs) if abs(one_minus_gs) > 1e-12 else float(span)
            num = vals[j] * w_sum + gs_pow * num
            den = w_sum + gs_pow * den
            phi_bar[j] = num / max(den, 1e-12)
        phi_T = float(vals[-1])
        res = (phi_T, phi_bar)
        phi_series_cache[key] = res
        return res

    turns_i64 = traj.turn.astype(np.int64, copy=False)
    dt_all = np.maximum(0, int(max_turn) - turns_i64)
    disc_w_all = np.power(gw, dt_all, dtype=np.float64)
    disc_s_all = np.power(gs, dt_all, dtype=np.float64)
    grid_turns_arr = np.asarray(grid_turns, dtype=np.int64)

    eff_term_r_win = compute_effective_terminal_r_win(
        outcomes,
        is_asymmetric=is_asymmetric,
        use_vts_terminal=use_vts_terminal,
        v_true_weights=v_true_weights,
        summary_csv=summary_csv,
        wars_csv=wars_csv,
        events_csv=events_csv,
        victory_focus=victory_focus,
    )

    for pid, p_idx in p_indices_map.items():
        term_w = float(eff_term_r_win.get(pid, outcomes.terminal_r_win.get(pid, 0.0)))

        # P0-1: Eliminated players discount relative to their OWN t_death = last_alive_turn,
        # NOT max_turn, so dying at T40 never gets ghost-turn discounted!
        is_dead_p = bool(outcomes.alive_at_end) and (not outcomes.alive_at_end.get(pid, True))
        if is_dead_p:
            if outcomes.last_alive_turn and pid in outcomes.last_alive_turn:
                t_death_p = int(outcomes.last_alive_turn[pid])
            elif p_idx.size > 0:
                t_death_p = int(turns_i64[p_idx].max())
            else:
                t_death_p = 0
            dt_p = np.maximum(0, t_death_p - turns_i64[p_idx])
            disc_w_p = np.power(gw, dt_p, dtype=np.float64)
        else:
            disc_w_p = disc_w_all[p_idx]

        rw_p = disc_w_p * term_w
        r_win[p_idx] = np.where(np.isfinite(rw_p), rw_p, 0.0).astype(np.float32)

        z_p = traj.z[p_idx]
        if p_idx.size > 0 and bool(np.all(z_p == z_p[0])):
            phi_T, phi_bar_arr = _get_phi_series(pid, z_p[0])
            t_p = turns_i64[p_idx]
            ge_max = t_p >= int(max_turn)
            pos_idx = np.searchsorted(grid_turns_arr, np.minimum(t_p, int(max_turn)), side="left")
            pos_idx = np.minimum(pos_idx, grid_turns_arr.size - 1)
            phi_bar_t = np.where(ge_max, phi_T, phi_bar_arr[pos_idx])
            gs_vals = 0.70 * disc_s_all[p_idx] * phi_T + 0.30 * phi_bar_t
            gs_vals = np.where(np.isfinite(gs_vals), gs_vals, 0.0)
            r_shape[p_idx] = np.clip(gs_vals, -1.45, 1.45).astype(np.float32)
        else:
            for i in p_idx.tolist():
                t = int(turns_i64[i])
                phi_T, phi_bar_arr = _get_phi_series(pid, traj.z[i])
                phi_bar_t = phi_T if t >= max_turn else float(phi_bar_arr[grid_pos[t]])
                gs_val = 0.70 * float(disc_s_all[i]) * phi_T + 0.30 * phi_bar_t
                if not math.isfinite(gs_val):
                    gs_val = 0.0
                r_shape[i] = float(max(-1.45, min(1.45, gs_val)))

    return r_win, r_shape


def compute_aux_targets_v3(
    traj: TrajBatchV2,
    outcomes: GameOutcomeTableV2,
    horizons: Sequence[int] = (25, 50, 100),
    state_delta_horizon: int = 10,
    d_s_empire: int = 36,
    include_terminal_vts: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-step multi-horizon economic snowball & empire-state delta targets for DenseAuxHeadV3.

    Horizons:
      - Positive horizon `h > 0`: realized delta in zero-sum
        `0.4*sci_share + 0.3*pop_share + 0.3*prod_or_cities_share` at `+h` turns
        (masked `0.0` when `t + h > max_turn`).
      - Negative horizon `h < 0` (e.g. `-1`, or enabled via `include_terminal_vts=True`):
        terminal turn `T` VTS outcome (`terminal_r_win_vts` on truncated VTS games, else
        `terminal_r_win`), 100% unmasked (`mask = 1.0`) for all `t <= max_turn`.

    Returns:
      - aux_horizon_targets: [N, H] float32 (`H=3` default `(25, 50, 100)`; `H=4` with `-1` / `include_terminal_vts=True`)
      - aux_horizon_mask:    [N, H] float32 validity mask
      - aux_next_delta:      [N, 36] float32 realized +10t empire state delta s[t+10, :36] - s[t, :36]
      - aux_next_delta_mask: [N] float32 validity mask (0.0 when t + 10 > player's last recorded turn)
    """
    eff_horizons = tuple(int(h) for h in horizons)
    if include_terminal_vts and (-1 not in eff_horizons):
        eff_horizons = eff_horizons + (-1,)

    n = len(traj)
    n_h = len(eff_horizons)
    aux_horizon_targets = np.zeros((n, n_h), dtype=np.float32)
    aux_horizon_mask = np.zeros((n, n_h), dtype=np.float32)
    aux_next_delta = np.zeros((n, d_s_empire), dtype=np.float32)
    aux_next_delta_mask = np.zeros((n,), dtype=np.float32)
    if n == 0:
        return aux_horizon_targets, aux_horizon_mask, aux_next_delta, aux_next_delta_mask

    sorted_turns = outcomes.sorted_turns
    turns_arr = np.asarray(sorted_turns, dtype=np.int64)
    m_turns = int(turns_arr.size)
    max_turn = int(outcomes.max_turn)
    econ_share = outcomes.econ_share
    s_emp = traj.s[:, :d_s_empire].astype(np.float32, copy=False)

    def _econ_at_vec(
        e_vals: np.ndarray,
        e_present: np.ndarray,
        target_ts: np.ndarray,
        require_gt: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.searchsorted(turns_arr, target_ts, side="left")
        idx_c = np.minimum(idx, m_turns - 1)
        exact_hit = (idx < m_turns) & (turns_arr[idx_c] == target_ts) & e_present[idx_c]

        cand_idx = np.empty_like(idx)
        ge_m = idx >= m_turns
        eq_0 = idx == 0
        mid = (~ge_m) & (~eq_0)

        cand_idx[ge_m] = m_turns - 1
        cand_idx[eq_0] = 0
        if np.any(mid):
            idx_m = idx[mid]
            t_lo = turns_arr[idx_m - 1]
            t_hi = turns_arr[idx_m]
            t_m = target_ts[mid]
            choose_lo = (t_m - t_lo) <= (t_hi - t_m)
            if require_gt is not None:
                choose_lo = choose_lo & (t_lo > require_gt[mid])
            cand_idx[mid] = np.where(choose_lo, idx_m - 1, idx_m)

        final_idx = np.where(exact_hit, idx_c, cand_idx)
        if require_gt is not None:
            valid = exact_hit | (turns_arr[cand_idx] > require_gt)
        else:
            valid = np.ones(target_ts.shape, dtype=bool)
        return e_vals[final_idx], valid

    uniq_pids = np.unique(traj.player_id)
    for pid_np in uniq_pids:
        pid = int(pid_np)
        p_idx = np.flatnonzero(traj.player_id == pid)
        if p_idx.size == 0:
            continue
        p_turns = traj.turn[p_idx].astype(np.int64, copy=False)

        # 1a. Multi-horizon zero-sum economic share deltas (+25t, +50t, +100t)
        e_map = econ_share.get(pid)
        if e_map and m_turns > 0:
            e_vals = np.array([float(e_map.get(int(tv), 0.0)) for tv in sorted_turns], dtype=np.float64)
            e_present = np.array([int(tv) in e_map for tv in sorted_turns], dtype=bool)
            cur_econ, cur_valid = _econ_at_vec(e_vals, e_present, p_turns, require_gt=None)
            for j, h in enumerate(eff_horizons):
                if h < 0:
                    continue
                fut_t = p_turns + int(h)
                in_range = cur_valid & (fut_t <= max_turn)
                if not np.any(in_range):
                    continue
                fut_econ, fut_valid = _econ_at_vec(
                    e_vals, e_present, fut_t[in_range], require_gt=p_turns[in_range]
                )
                ok_rows = p_idx[in_range][fut_valid]
                if ok_rows.size > 0:
                    aux_horizon_targets[ok_rows, j] = (
                        fut_econ[fut_valid] - cur_econ[in_range][fut_valid]
                    ).astype(np.float32)
                    aux_horizon_mask[ok_rows, j] = 1.0

        # 1b. Terminal-VTS aux horizon (h < 0, e.g. h == -1 -> terminal turn T, 100% unmasked for t <= T)
        for j, h in enumerate(eff_horizons):
            if h >= 0:
                continue
            if (not outcomes.true_victory) and outcomes.vts_valid and outcomes.terminal_r_win_vts:
                has_pid = pid in outcomes.terminal_r_win_vts
                term_val = float(outcomes.terminal_r_win_vts.get(pid, 0.0))
            else:
                has_pid = pid in outcomes.terminal_r_win
                term_val = float(outcomes.terminal_r_win.get(pid, 0.0))
            if not has_pid or not math.isfinite(term_val):
                continue
            in_range = p_turns <= max_turn
            if np.any(in_range):
                ok_rows = p_idx[in_range]
                aux_horizon_targets[ok_rows, j] = np.float32(term_val)
                aux_horizon_mask[ok_rows, j] = 1.0

        # 2. Realized +10t empire state delta s[t+10, :36] - s[t, :36]
        order = np.argsort(p_turns, kind="mergesort")
        p_idx_ord = p_idx[order]
        p_turns_ord = p_turns[order]
        u_turns, first_pos = np.unique(p_turns_ord, return_index=True)
        if u_turns.size > 0:
            u_states = s_emp[p_idx_ord[first_pos]]
            fut_t = p_turns + int(state_delta_horizon)
            ok = fut_t <= int(u_turns[-1])
            if np.any(ok):
                ok_rows = p_idx[ok]
                f_idx = np.searchsorted(u_turns, fut_t[ok], side="left")
                aux_next_delta[ok_rows] = np.clip(u_states[f_idx] - s_emp[ok_rows], -10.0, 10.0)
                aux_next_delta_mask[ok_rows] = 1.0

    return aux_horizon_targets, aux_horizon_mask, aux_next_delta, aux_next_delta_mask


def anneal_alpha(
    iteration: int,
    total_iterations: int,
    alpha_start: float = 0.60,
    alpha_end: float = 0.30,
) -> float:
    """Cosine-annealed shaping weight alpha(iter) from alpha_start down to alpha_end."""
    if total_iterations <= 1:
        return float(alpha_start)
    frac = min(1.0, max(0.0, float(iteration) / float(total_iterations - 1)))
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(alpha_end + (alpha_start - alpha_end) * cos_decay)


# ---------------------------------------------------------------------------
# PyTorch Dataset v2
# ---------------------------------------------------------------------------
def _find_traj_file(gdir: Path) -> Optional[Path]:
    """Return `traj_v2.cvtraj` if present, else fallback to `traj.cvtraj`."""
    p_v2 = gdir / "traj_v2.cvtraj"
    if p_v2.exists():
        return p_v2
    p_v1 = gdir / "traj.cvtraj"
    if p_v1.exists():
        return p_v1
    return None


class CivTrajectoryDatasetV2(Dataset):
    """In-memory columnar PyTorch Dataset over one or more Civ V v2 rollout directories."""

    def __init__(
        self,
        game_dirs: Sequence[Union[str, Path]],
        gamma: float = 0.9990,
        max_games: Optional[int] = None,
        gamma_win: Optional[float] = None,
        gamma_shape: float = 0.992,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to instantiate CivTrajectoryDatasetV2")
        super().__init__()
        self.gamma = float(gamma_win if gamma_win is not None else gamma)
        self.gamma_win = self.gamma
        self.gamma_shape = float(gamma_shape)

        batches: List[TrajBatchV2] = []
        r_wins: List[np.ndarray] = []
        r_shapes: List[np.ndarray] = []
        self.num_games = 0

        dirs = [Path(d) for d in game_dirs]
        if max_games is not None:
            dirs = dirs[:max_games]

        for gdir in dirs:
            traj_path = _find_traj_file(gdir)
            summary_path = gdir / "summary.csv"
            if traj_path is None or not summary_path.exists():
                continue
            traj = read_cvtraj_v2(traj_path)
            if len(traj) == 0:
                continue
            wars_path = gdir / "wars.csv"
            events_path = gdir / "events.csv"
            stdout_path = gdir / "stdout.txt"
            outcomes = parse_game_outcomes_v2(
                summary_path,
                wars_csv=wars_path if wars_path.exists() else None,
                events_csv=events_path if events_path.exists() else None,
                stdout_txt=stdout_path if stdout_path.exists() else None,
            )
            rw, rs = compute_decomposed_returns_v2(
                traj, outcomes, gamma=self.gamma, gamma_win=self.gamma_win, gamma_shape=self.gamma_shape
            )
            batches.append(traj)
            r_wins.append(rw)
            r_shapes.append(rs)
            self.num_games += 1

        if not batches:
            raise ValueError(f"No valid v2 game trajectories found in {len(dirs)} directories")

        self.hook_id = torch.from_numpy(np.concatenate([b.hook_id for b in batches]))
        self.civ_id = torch.from_numpy(np.concatenate([b.civ_id for b in batches]))
        self.turn = torch.from_numpy(np.concatenate([b.turn for b in batches]))
        self.player_id = torch.from_numpy(np.concatenate([b.player_id for b in batches]))
        self.chosen_idx = torch.from_numpy(np.concatenate([b.chosen_idx for b in batches]))
        self.temp = torch.from_numpy(np.concatenate([b.temp for b in batches])).clamp(min=1e-4)
        self.old_log_prob = torch.from_numpy(np.concatenate([b.log_prob for b in batches]))
        self.z = torch.from_numpy(np.concatenate([b.z for b in batches], axis=0))
        self.m = torch.from_numpy(np.concatenate([b.m for b in batches], axis=0))
        self.s = torch.from_numpy(np.concatenate([b.s for b in batches], axis=0))
        self.base_scores = torch.from_numpy(np.concatenate([b.base_scores for b in batches], axis=0))
        self.cands = torch.from_numpy(np.concatenate([b.cands for b in batches], axis=0))
        self.cand_mask = torch.from_numpy(np.concatenate([b.cand_mask for b in batches], axis=0))
        self.r_win = torch.from_numpy(np.concatenate(r_wins))
        self.r_shape = torch.from_numpy(np.concatenate(r_shapes))

        # Balance ultra-high-frequency hooks (e.g. H6 TACTICAL_TEMPO fires ~80% of steps)
        # so strategic hooks (H0..H5) are not drowned out and CPU DDP stays ~5x faster.
        if int(self.hook_id.shape[0]) > 4096:
            h_np = self.hook_id.numpy()
            other_mask = h_np != 6
            n_other = int(other_mask.sum())
            h6_idx = np.flatnonzero(h_np == 6)
            max_h6 = max(n_other, 2048)
            if h6_idx.shape[0] > max_h6:
                stride = np.linspace(0, h6_idx.shape[0] - 1, num=max_h6, dtype=np.int64)
                keep = np.sort(np.concatenate([np.flatnonzero(other_mask), h6_idx[stride]]))
                keep_t = torch.from_numpy(keep)
                for attr in (
                    "hook_id", "civ_id", "turn", "player_id", "chosen_idx", "temp",
                    "old_log_prob", "z", "m", "s", "base_scores", "cands", "cand_mask",
                    "r_win", "r_shape",
                ):
                    setattr(self, attr, getattr(self, attr)[keep_t])

    @classmethod
    def from_root(
        cls,
        root_dir: Union[str, Path],
        gamma: float = 0.9990,
        max_games: Optional[int] = None,
        gamma_win: Optional[float] = None,
        gamma_shape: float = 0.992,
    ) -> "CivTrajectoryDatasetV2":
        """Discover all subdirectories containing `traj_v2.cvtraj` or `traj.cvtraj` + `summary.csv`."""
        root = Path(root_dir)
        found = set()
        for pat in ("traj_v2.cvtraj", "traj.cvtraj"):
            for p in root.rglob(pat):
                if (p.parent / "summary.csv").exists():
                    found.add(p.parent)
        return cls(
            sorted(found),
            gamma=gamma,
            max_games=max_games,
            gamma_win=gamma_win,
            gamma_shape=gamma_shape,
        )

    def __len__(self) -> int:
        return int(self.hook_id.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "hook_id": self.hook_id[idx],
            "civ_id": self.civ_id[idx],
            "z": self.z[idx],
            "m": self.m[idx],
            "s": self.s[idx],
            "base_scores": self.base_scores[idx],
            "cands": self.cands[idx],
            "cand_mask": self.cand_mask[idx],
            "chosen_idx": self.chosen_idx[idx],
            "temp": self.temp[idx],
            "old_log_prob": self.old_log_prob[idx],
            "r_win": self.r_win[idx],
            "r_shape": self.r_shape[idx],
        }
