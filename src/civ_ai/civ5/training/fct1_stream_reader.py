"""Fast Python/NumPy bridge for C++ `CivFCNet::FCT1Recorder` binary streams.

Matches `cpp/policy/CivFullControlNet.h` (`FCT1Header`, `FCT1_FRAME_WORLD`,
`FCT1_FRAME_DECISION`, `FCT1_FRAME_OUTCOME`, `WriteWorldFrameLocked`,
`WriteDecisionFrameLocked`, `RecordOutcome`) byte-for-byte, including:
  - 2-bit packed pairwise `rel_id[64][64]` (`1024` bytes per world frame)
  - Active-only world token features (`feat_dtype` = FP16 or FP32)
  - Optional trailing `mem[64]` and `plan_probs[10]` vectors per world frame
  - Variable-K candidate arrays (`cand_verb[K]`, `cand_ptr[K]`, `cand_rel_qr[K][2]`,
    `cand_feat[K][16]`)

Public API:
  - `read_cpp_fct1_stream(path, *, allow_truncated=False) -> CppFCT1Stream`
  - `cpp_fct1_files_to_bc_dataset(paths, filter_meta_by_path=None, micro_keep_rate=0.15, scrub_wonders=True, ...)`
  - `verify_live_fct1_logprob_parity(fct1_path, model, max_decisions=200, ...)`
  - `cpp_fct1_to_rl_trajectory(path, ...)`
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from civ_ai.civ5.models.pure_civformer import (
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_ENTITY_AUX_TARGETS,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    SUPPORTED_D_WORLD_IN,
    WORLD_SLOT_EMP,
    _CivFormerBase,
)
from civ_ai.civ5.training.fc_rl_ops import (
    DOMAIN_TO_ID,
    GAMMA_SHAPE_TURN,
    GAMMA_WIN_TURN,
    SHAPING_CUMULATIVE_CAP,
)
from civ_ai.civ5.training.pure_civformer_bc import (
    DecisionRecord,
    PureCivFormerBCDataset,
    WorldEpochRecord,
)

# Public alias matching prompt & training scripts
BCDataset = PureCivFormerBCDataset

# ============================================================================
# Exact C++ FCT1Recorder Binary Constants (cpp/policy/CivFullControlNet.h)
# ============================================================================

CPP_FCT1_MAGIC: int = 0x31544346  # Little-endian ASCII "FCT1"
CPP_FCT1_VERSION: int = 1
CPP_FCT1_DTYPE_FP32: int = 0
CPP_FCT1_DTYPE_FP16: int = 1
FCT1_FLAG_VARLEN_WORLD: int = 1 << 0
VALID_VARLEN_WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)

FCT1_FRAME_WORLD: int = 1
FCT1_FRAME_DECISION: int = 2
FCT1_FRAME_OUTCOME: int = 3

MAX_CANDS: int = 64

# Exact struct layouts verified against CivFullControlNet.h (LP64 / LLP64 little-endian, 0 padding):
#   FCT1Header:        magic(u32), version(u32), d_w(u32), d_cand(u32), feat_dtype(u32), reserved(u32) -> 24B
#   WorldMeta:         world_epoch_id(u32), turn(i32), seat(i32), map_w(i16), map_h(i16),
#                      wrap_x(u8), n_active(u8), has_mem_plan(u8), reserved(u8) -> 20B
#   DecMeta:           turn(i32), seat(i32), sub_id(u8), is_teacher(u8), origin_code(u8), num_cands(u8),
#                      world_epoch_id(u32), act_q(i16), act_r(i16), chosen_idx(i16), reserved(i16),
#                      log_prob(f32), value_est(f32) -> 32B
#   FCT1OutcomeRecord: seat(i32), final_turn(i32), final_rank(u8), won_flag(u8), victory_type(u8),
#                      reserved(u8), real_vts(f32) -> 16B
_HEADER_STRUCT = struct.Struct("<6I")
_FRAME_TYPE_STRUCT = struct.Struct("<I")
_WORLD_META_STRUCT = struct.Struct("<Iii2h4B")
_DEC_META_STRUCT = struct.Struct("<2i4BI4h2f")
_OUTCOME_STRUCT = struct.Struct("<2i4Bf")

assert _HEADER_STRUCT.size == 24
assert _WORLD_META_STRUCT.size == 20
assert _DEC_META_STRUCT.size == 32
assert _OUTCOME_STRUCT.size == 16

_REL_PACKED_BYTES: int = (L_WORLD * L_WORLD) // 4  # 1024 bytes
_HEX_QR_BYTES: int = L_WORLD * 2 * 2               # 256 bytes

# Exact mapping from C++ CivFC::Subsystem (0..14) -> fc_rl_ops.FULL_CONTROL_DOMAINS (0..13)
SUBSYSTEM_TO_RL_DOMAIN_ID: Tuple[int, ...] = (
    DOMAIN_TO_ID["RESEARCH"],             # 0  SUB_RESEARCH
    DOMAIN_TO_ID["CITY_PRODUCTION"],      # 1  SUB_CITY_PRODUCTION
    DOMAIN_TO_ID["CITY_MGMT"],            # 2  SUB_CITY_CITIZENS
    DOMAIN_TO_ID["CITY_MGMT"],            # 3  SUB_CITY_PURCHASE
    DOMAIN_TO_ID["CITY_COMBAT"],          # 4  SUB_CITY_COMBAT
    DOMAIN_TO_ID["CITY_MGMT"],            # 5  SUB_CITY_CONQUEST
    DOMAIN_TO_ID["POLICY_RELIGION"],      # 6  SUB_POLICY_CIVICS
    DOMAIN_TO_ID["POLICY_RELIGION"],      # 7  SUB_RELIGION
    DOMAIN_TO_ID["TRADE_ROUTE"],          # 8  SUB_TRADE_ROUTE
    DOMAIN_TO_ID["SETTLER_WORKER"],       # 9  SUB_SETTLER_WORKER
    DOMAIN_TO_ID["MILITARY_OP"],          # 10 SUB_MILITARY_OP
    DOMAIN_TO_ID["UNIT_ORDER"],           # 11 SUB_UNIT_ORDER
    DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"],  # 12 SUB_DIPLOMACY_PROACTIVE
    DOMAIN_TO_ID["CITY_STATE_DIPLO"],     # 13 SUB_ESPIONAGE_CONGRESS
    DOMAIN_TO_ID["GREAT_PERSON"],         # 14 SUB_GREAT_PEOPLE
)
assert len(SUBSYSTEM_TO_RL_DOMAIN_ID) == N_SUBSYSTEMS

# Civ 5 victory name -> 5-way win_type class (0..4)
_VICTORY_NAME_TO_CLASS: Dict[str, int] = {
    "VICTORY_DOMINATION": 0,
    "DOMINATION": 0,
    "VICTORY_SPACE_RACE": 1,
    "SPACE_RACE": 1,
    "SCIENCE": 1,
    "VICTORY_CULTURAL": 2,
    "CULTURAL": 2,
    "CULTURE": 2,
    "VICTORY_DIPLOMATIC": 3,
    "DIPLOMATIC": 3,
    "DIPLO": 3,
    "VICTORY_TIME": 4,
    "TIME": 4,
    "SCORE": 4,
}


# ============================================================================
# Parsed C++ FCT1 Stream Dataclasses
# ============================================================================

@dataclass
class CppFCT1Header:
    magic: int
    version: int
    d_w: int
    d_cand: int
    feat_dtype: int
    reserved: int

    @property
    def is_varlen(self) -> bool:
        return bool(self.reserved & FCT1_FLAG_VARLEN_WORLD)

    @property
    def dtype_name(self) -> str:
        return "fp16" if self.feat_dtype == CPP_FCT1_DTYPE_FP16 else "fp32"


@dataclass
class CppWorldFrame:
    world_epoch_id: int
    turn: int
    seat: int
    map_w: int
    map_h: int
    wrap_x: bool
    n_active: int
    has_mem_plan: bool
    type_id: np.ndarray               # [64] uint8
    mask: np.ndarray                  # [64] bool
    hex_qr: np.ndarray                # [64, 2] int16
    rel_id: Optional[np.ndarray]      # [64, 64] uint8 (None when unpack_rel=False until requested)
    feat: np.ndarray                  # [64, 24] float32
    mem: Optional[np.ndarray] = None  # [64] float32
    plan_probs: Optional[np.ndarray] = None  # [10] float32
    rel_packed: Optional[np.ndarray] = None  # [1024] uint8 (raw 2-bit packed when unpack_rel=False)

    @property
    def effective_map_w(self) -> int:
        return int(self.map_w) if (self.wrap_x and self.map_w > 0) else 0

    def get_rel_id(self) -> np.ndarray:
        l_w = int(self.type_id.shape[0])
        if self.rel_id is not None:
            return self.rel_id
        if self.rel_packed is not None:
            return _unpack_rel_2bit(self.rel_packed, l_world=l_w)
        return np.full((l_w, l_w), 3, dtype=np.uint8)


@dataclass
class CppDecisionFrame:
    turn: int
    seat: int
    sub_id: int
    is_teacher: bool
    origin_code: int
    num_cands: int
    world_epoch_id: int
    act_qr: np.ndarray       # [2] int16
    chosen_idx: int
    log_prob: float
    value_est: float
    act_feat: np.ndarray     # [16] float32
    cand_verb: np.ndarray    # [K] uint8
    cand_ptr: np.ndarray     # [K] int8
    cand_rel_qr: np.ndarray  # [K, 2] int16
    cand_feat: np.ndarray    # [K, 16] float32


@dataclass
class CppOutcomeFrame:
    seat: int
    final_turn: int
    final_rank: int
    won_flag: bool
    victory_type: int
    real_vts: float


@dataclass
class CppFCT1Stream:
    header: CppFCT1Header
    worlds: List[CppWorldFrame]
    decisions: List[CppDecisionFrame]
    outcomes: List[CppOutcomeFrame]
    bytes_read: int = 0
    world_index_by_seat_epoch: Dict[Tuple[int, int], int] = field(default_factory=dict)
    outcome_by_seat: Dict[int, CppOutcomeFrame] = field(default_factory=dict)

    def get_world(self, seat: int, world_epoch_id: int) -> Optional[CppWorldFrame]:
        idx = self.world_index_by_seat_epoch.get((int(seat), int(world_epoch_id)))
        return self.worlds[idx] if idx is not None else None


# ============================================================================
# Fast Vectorized Binary Stream Reader (`read_cpp_fct1_stream`)
# ============================================================================

_FCT1Source = Union[str, os.PathLike[str], bytes, bytearray, memoryview, io.BytesIO]


def _read_raw_bytes(path: _FCT1Source) -> Tuple[Union[bytes, bytearray, memoryview], str]:
    """Load raw FCT1 bytes from a file path OR directly from in-memory bytes/memoryview/BytesIO
    (eliminating `/dev/shm` tempfile write+reread!). Automatically decompresses `.gz` / `.zst`."""
    if isinstance(path, io.BytesIO):
        buf = path.getbuffer()
        if len(buf) >= 2 and bytes(buf[:2]) == b"\x1f\x8b":
            return gzip.decompress(buf), "<BytesIO.gz>"
        return buf, "<BytesIO>"
    if isinstance(path, (bytes, bytearray, memoryview)):
        mv = memoryview(path)
        if len(mv) >= 2 and bytes(mv[:2]) == b"\x1f\x8b":
            return gzip.decompress(mv), "<bytes.gz>"
        return path, "<bytes>"
    p = str(path)
    if p.endswith(".zst"):
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as exc:
            raise ImportError("Reading .zst FCT1 streams requires `zstandard` installed") from exc
        with open(p, "rb") as fp:
            return zstd.ZstdDecompressor().decompress(fp.read()), p
    if p.endswith(".gz"):
        with gzip.open(p, "rb") as fp:
            return fp.read(), p
    with open(p, "rb") as fp:
        return fp.read(), p


def _unpack_rel_2bit(packed_bytes: np.ndarray, l_world: int = L_WORLD) -> np.ndarray:
    """Vectorized unpack of `(L*L)/4` bytes -> `[L, L]` uint8 2-bit relation buckets."""
    out = np.empty(l_world * l_world, dtype=np.uint8)
    out[0::4] = packed_bytes & 0x03
    out[1::4] = (packed_bytes >> 2) & 0x03
    out[2::4] = (packed_bytes >> 4) & 0x03
    out[3::4] = (packed_bytes >> 6) & 0x03
    return out.reshape(l_world, l_world)


def read_cpp_fct1_stream(
    path: _FCT1Source,
    *,
    allow_truncated: bool = False,
    seats: Optional[Iterable[int]] = None,
    unpack_rel: bool = True,
) -> CppFCT1Stream:
    """Parse a C++ `CivFCNet::FCT1Recorder` streaming `.fct1` file or in-memory buffer byte-for-byte.

    Supports raw `.fct1`, `.fct1.gz`, `.fct1.zst` (when `zstandard` is installed), and direct
    in-memory `bytes` / `bytearray` / `memoryview` / `io.BytesIO` buffers (zero tempfile I/O!).
    When `seats` is provided, skips copying/unpacking frames for discarded seats entirely;
    when `unpack_rel=False`, retains compact 2-bit packed `rel_packed[1024]` instead of
    eagerly unpacking `rel_id[64][64]`.
    """
    raw, src_label = _read_raw_bytes(path)
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < _HEADER_STRUCT.size:
        raise ValueError(f"Truncated C++ FCT1 header ({n_bytes}B < 24B) in {src_label}")

    magic, version, d_w, d_cand, feat_dtype, reserved = _HEADER_STRUCT.unpack_from(mv, 0)
    if magic != CPP_FCT1_MAGIC:
        raise ValueError(f"Invalid C++ FCT1 magic 0x{magic:08x} in {src_label}")
    if version != CPP_FCT1_VERSION:
        raise ValueError(f"Unsupported C++ FCT1 version {version} in {src_label}")
    if int(d_w) not in SUPPORTED_D_WORLD_IN or d_cand != D_CAND_IN:
        raise ValueError(
            f"C++ FCT1 dims (d_w={d_w}, d_cand={d_cand}) != expected ({SUPPORTED_D_WORLD_IN}, {D_CAND_IN}) in {src_label}"
        )
    file_d_w = int(d_w)
    if feat_dtype not in (CPP_FCT1_DTYPE_FP32, CPP_FCT1_DTYPE_FP16):
        raise ValueError(f"Unsupported C++ FCT1 feat_dtype={feat_dtype} in {src_label}")

    header = CppFCT1Header(
        magic=int(magic),
        version=int(version),
        d_w=int(d_w),
        d_cand=int(d_cand),
        feat_dtype=int(feat_dtype),
        reserved=int(reserved),
    )

    is_fp16 = feat_dtype == CPP_FCT1_DTYPE_FP16
    is_varlen = bool(int(reserved) & FCT1_FLAG_VARLEN_WORLD)
    f_dtype = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_elem_bytes = 2 if is_fp16 else 4
    ptr_dtype = np.dtype("<i2") if is_varlen else np.dtype(np.int8)
    ptr_elem_bytes = 2 if is_varlen else 1
    allowed_seats = frozenset(int(s) for s in seats) if seats is not None else None

    pos = _HEADER_STRUCT.size

    worlds: List[CppWorldFrame] = []
    decisions: List[CppDecisionFrame] = []
    outcomes: List[CppOutcomeFrame] = []
    world_idx_map: Dict[Tuple[int, int], int] = {}
    outcome_map: Dict[int, CppOutcomeFrame] = {}

    mem_plan_bytes = (D_MEM + N_PLANS) * f_elem_bytes
    act_feat_bytes = D_ACT_IN * f_elem_bytes

    while pos < n_bytes:
        if pos + 4 > n_bytes:
            if allow_truncated:
                break
            raise ValueError(f"Truncated frame header at offset {pos}/{n_bytes} in {src_label}")
        (ftype,) = _FRAME_TYPE_STRUCT.unpack_from(mv, pos)
        pos += 4

        if ftype == FCT1_FRAME_WORLD:
            if pos + _WORLD_META_STRUCT.size > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated WORLD frame header at offset {pos}/{n_bytes} in {src_label}")

            (
                world_epoch_id,
                turn,
                seat,
                map_w,
                map_h,
                wrap_x,
                n_active_meta,
                has_mem_plan,
                raw_l_world,
            ) = _WORLD_META_STRUCT.unpack_from(mv, pos)
            pos += _WORLD_META_STRUCT.size

            if is_varlen:
                l_w = int(raw_l_world) if int(raw_l_world) != 0 else L_WORLD
                if l_w not in VALID_VARLEN_WORLD_BUCKETS:
                    raise ValueError(
                        f"Unsupported varlen world bucket L={l_w} at offset {pos - 1}/{n_bytes} in {src_label}"
                    )
            else:
                l_w = L_WORLD
            hex_qr_bytes = l_w * 2 * 2
            rel_packed_bytes = (l_w * l_w) // 4
            world_fixed_tail = l_w + l_w + hex_qr_bytes + rel_packed_bytes
            if pos + world_fixed_tail > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated WORLD frame tail at offset {pos}/{n_bytes} in {src_label}")

            # Fast zero-copy skip for discarded seats: never copy arrays or unpack rel_id[L][L]!
            if allowed_seats is not None and int(seat) not in allowed_seats:
                mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos + l_w)
                n_active_mask = int(np.count_nonzero(mask_u8))
                skip_bytes = (
                    world_fixed_tail
                    + n_active_mask * file_d_w * f_elem_bytes
                    + (mem_plan_bytes if has_mem_plan != 0 else 0)
                )
                if pos + skip_bytes > n_bytes:
                    if allow_truncated:
                        break
                    raise ValueError(f"Truncated WORLD payload at offset {pos}/{n_bytes} in {src_label}")
                pos += skip_bytes
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos).copy()
            pos += l_w
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos)
            mask = (mask_u8 != 0).copy()
            pos += l_w
            hex_qr = np.frombuffer(mv, dtype="<i2", count=l_w * 2, offset=pos).reshape(l_w, 2).copy()
            pos += hex_qr_bytes
            rel_packed_view = np.frombuffer(mv, dtype=np.uint8, count=rel_packed_bytes, offset=pos)
            if unpack_rel:
                rel_id: Optional[np.ndarray] = _unpack_rel_2bit(rel_packed_view, l_world=l_w)
                rel_packed_arr: Optional[np.ndarray] = None
            else:
                rel_id = None
                rel_packed_arr = rel_packed_view.copy()
            pos += rel_packed_bytes

            # Active-only features in ascending slot order (matches C++ `for i in 0..L-1: if mask[i]`)
            n_active_mask = int(np.count_nonzero(mask))
            feat_bytes = n_active_mask * file_d_w * f_elem_bytes
            extra_mp_bytes = mem_plan_bytes if has_mem_plan != 0 else 0
            if pos + feat_bytes + extra_mp_bytes > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated WORLD payload at offset {pos}/{n_bytes} in {src_label}")

            feat = np.zeros((l_w, file_d_w), dtype=np.float32)
            if n_active_mask > 0:
                active_vals = np.frombuffer(
                    mv, dtype=f_dtype, count=n_active_mask * file_d_w, offset=pos
                )
                feat[mask] = active_vals.astype(np.float32, copy=False).reshape(n_active_mask, file_d_w)
                pos += feat_bytes

            mem_vec: Optional[np.ndarray] = None
            plan_vec: Optional[np.ndarray] = None
            if has_mem_plan != 0:
                mem_vec = np.frombuffer(mv, dtype=f_dtype, count=D_MEM, offset=pos).astype(np.float32).copy()
                pos += D_MEM * f_elem_bytes
                plan_vec = np.frombuffer(mv, dtype=f_dtype, count=N_PLANS, offset=pos).astype(np.float32).copy()
                pos += N_PLANS * f_elem_bytes

            wf = CppWorldFrame(
                world_epoch_id=int(world_epoch_id),
                turn=int(turn),
                seat=int(seat),
                map_w=int(map_w),
                map_h=int(map_h),
                wrap_x=bool(wrap_x != 0),
                n_active=int(n_active_meta),
                has_mem_plan=bool(has_mem_plan != 0),
                type_id=type_id,
                mask=mask,
                hex_qr=hex_qr,
                rel_id=rel_id,
                feat=feat,
                mem=mem_vec,
                plan_probs=plan_vec,
                rel_packed=rel_packed_arr,
            )
            world_idx_map[(wf.seat, wf.world_epoch_id)] = len(worlds)
            worlds.append(wf)

        elif ftype == FCT1_FRAME_DECISION:
            if pos + _DEC_META_STRUCT.size + act_feat_bytes > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated DECISION frame header at offset {pos}/{n_bytes} in {src_label}")

            (
                turn,
                seat,
                sub_id,
                is_teacher,
                origin_code,
                num_cands,
                world_epoch_id,
                act_q,
                act_r,
                chosen_idx,
                _d_res,
                log_prob,
                value_est,
            ) = _DEC_META_STRUCT.unpack_from(mv, pos)
            pos += _DEC_META_STRUCT.size

            if num_cands > MAX_CANDS:
                raise ValueError(f"Invalid num_cands={num_cands} > {MAX_CANDS} at offset {pos} in {src_label}")

            k = int(num_cands)
            cands_bytes = k * (1 + ptr_elem_bytes + 4 + D_CAND_IN * f_elem_bytes)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated DECISION payload at offset {pos}/{n_bytes} in {src_label}")

            if allowed_seats is not None and int(seat) not in allowed_seats:
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dtype, count=D_ACT_IN, offset=pos).astype(np.float32).copy()
            pos += act_feat_bytes

            if k > 0:
                cand_verb = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
                pos += k
                cand_ptr = np.frombuffer(mv, dtype=ptr_dtype, count=k, offset=pos).copy()
                pos += k * ptr_elem_bytes
                cand_rel_qr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
                pos += k * 4
                cand_feat = (
                    np.frombuffer(mv, dtype=f_dtype, count=k * D_CAND_IN, offset=pos)
                    .astype(np.float32)
                    .reshape(k, D_CAND_IN)
                    .copy()
                )
                pos += k * D_CAND_IN * f_elem_bytes
            else:
                cand_verb = np.empty((0,), dtype=np.uint8)
                cand_ptr = np.empty((0,), dtype=ptr_dtype)
                cand_rel_qr = np.empty((0, 2), dtype=np.int16)
                cand_feat = np.empty((0, D_CAND_IN), dtype=np.float32)

            decisions.append(
                CppDecisionFrame(
                    turn=int(turn),
                    seat=int(seat),
                    sub_id=int(sub_id),
                    is_teacher=bool(is_teacher != 0),
                    origin_code=int(origin_code),
                    num_cands=k,
                    world_epoch_id=int(world_epoch_id),
                    act_qr=np.array([act_q, act_r], dtype=np.int16),
                    chosen_idx=int(chosen_idx),
                    log_prob=float(log_prob),
                    value_est=float(value_est),
                    act_feat=act_feat,
                    cand_verb=cand_verb,
                    cand_ptr=cand_ptr,
                    cand_rel_qr=cand_rel_qr,
                    cand_feat=cand_feat,
                )
            )

        elif ftype == FCT1_FRAME_OUTCOME:
            if pos + _OUTCOME_STRUCT.size > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated OUTCOME frame at offset {pos}/{n_bytes} in {src_label}")
            seat, final_turn, final_rank, won_flag, victory_type, _o_res, real_vts = _OUTCOME_STRUCT.unpack_from(
                mv, pos
            )
            pos += _OUTCOME_STRUCT.size
            oc = CppOutcomeFrame(
                seat=int(seat),
                final_turn=int(final_turn),
                final_rank=int(final_rank),
                won_flag=bool(won_flag != 0),
                victory_type=int(victory_type),
                real_vts=float(real_vts),
            )
            outcomes.append(oc)
            outcome_map[oc.seat] = oc

        else:
            raise ValueError(f"Unknown C++ FCT1 frame type {ftype} at offset {pos - 4}/{n_bytes} in {src_label}")

    return CppFCT1Stream(
        header=header,
        worlds=worlds,
        decisions=decisions,
        outcomes=outcomes,
        bytes_read=pos,
        world_index_by_seat_epoch=world_idx_map,
        outcome_by_seat=outcome_map,
    )


# ============================================================================
# Council 1/2 P0 Hygiene & Target Extraction Helpers
# ============================================================================

def _lookup_meta_for_path(
    path: Union[str, os.PathLike[str]],
    filter_meta_by_path: Optional[Mapping[Any, Mapping[str, Any]]],
) -> Optional[Mapping[str, Any]]:
    if not filter_meta_by_path:
        return None
    p = Path(path)
    for key in (p, str(p), str(p.resolve()), p.name, p.stem):
        if key in filter_meta_by_path:
            return filter_meta_by_path[key]
    return None


def _parse_win_type(meta: Optional[Mapping[str, Any]], outcome: Optional[CppOutcomeFrame]) -> int:
    if meta is not None:
        vname = str(meta.get("final_victory_type", "")).strip().upper()
        if vname in _VICTORY_NAME_TO_CLASS:
            return _VICTORY_NAME_TO_CLASS[vname]
        vid = meta.get("final_victory_id")
        if vid is not None:
            iv = int(vid)
            if 0 <= iv < 5:
                return iv
    if outcome is not None and outcome.won_flag:
        iv = int(outcome.victory_type)
        if 0 <= iv < 5:
            return iv
    return -1


def _parse_final_rank(meta: Optional[Mapping[str, Any]], outcome: Optional[CppOutcomeFrame], won: bool) -> int:
    if outcome is not None:
        r = int(outcome.final_rank)
        if won:
            # Handle both 1-based (1 = 1st place) and 0-based (0 = 1st place) conventions cleanly
            if r == 1 or r == 0:
                return 0
        if 1 <= r <= 6:
            return r - 1
    if won:
        return 0
    if meta is not None and "final_rank" in meta and meta["final_rank"] is not None:
        r = int(meta["final_rank"])
        if 0 <= r < 6:
            return r
        if 1 <= r <= 6:
            return r - 1
    return -1


def compute_zero_wonder_vts_ranks(
    last_rows: Sequence[Mapping[str, Any]],
    *,
    ss_parts_by_seat: Optional[Mapping[int, int]] = None,
    orig_caps_by_seat: Optional[Mapping[int, int]] = None,
) -> Tuple[Dict[int, int], Dict[int, float], Dict[int, bool]]:
    """Canonical unified Zero-Wonder Real-Empire VTS ranker shared by BOTH Training & Eval (P0-6 Fix).

    Uses exact `summary.csv` columns (`science`, `cities`, `military_might`, `production`,
    `population`, `techs`) with STRICTLY ZERO World Wonder or Civ 5 engine score credit.
    Optional SS parts / captured original capitals tiebreaker rewards real win progression.
    Eliminated seats (`alive == 0` or `cities <= 0`) ALWAYS receive rank 6 (`vts = -1.0`).
    """
    def _fv(r: Mapping[str, Any], *keys: str) -> float:
        for k in keys:
            if k in r and r[k] not in (None, ""):
                try:
                    return float(r[k])
                except Exception:
                    pass
        return 0.0

    tot_sci = max(1e-6, sum(max(0.0, _fv(r, "science")) for r in last_rows))
    tot_cit = max(1e-6, sum(max(0.0, _fv(r, "cities")) for r in last_rows))
    tot_mil = max(1e-6, sum(max(0.0, _fv(r, "military_might", "might")) for r in last_rows))
    tot_prd = max(1e-6, sum(max(0.0, _fv(r, "production")) for r in last_rows))
    tot_pop = max(1e-6, sum(max(0.0, _fv(r, "population", "pop")) for r in last_rows))
    tot_tec = max(1e-6, sum(max(0.0, _fv(r, "techs")) for r in last_rows))

    vts_entries: List[Tuple[float, int]] = []
    for r in last_rows:
        pid = int(_fv(r, "player", "seat"))
        c_i = max(0.0, _fv(r, "cities"))
        al_raw = r.get("alive", None)
        is_alive = (c_i > 0.0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
        if not is_alive:
            vts_val = -1.0
        else:
            ss_bonus = 0.03 * float(max(0, ss_parts_by_seat.get(pid, 0))) if ss_parts_by_seat else 0.0
            cap_bonus = 0.03 * float(max(0, orig_caps_by_seat.get(pid, 1) - 1)) if orig_caps_by_seat else 0.0
            vts_val = (
                0.24 * (max(0.0, _fv(r, "science")) / tot_sci)
                + 0.18 * (c_i / tot_cit)
                + 0.18 * (max(0.0, _fv(r, "military_might", "might")) / tot_mil)
                + 0.15 * (max(0.0, _fv(r, "production")) / tot_prd)
                + 0.15 * (max(0.0, _fv(r, "population", "pop")) / tot_pop)
                + 0.10 * (max(0.0, _fv(r, "techs")) / tot_tec)
                + ss_bonus
                + cap_bonus
            )
        vts_entries.append((vts_val, pid))
    vts_entries.sort(reverse=True)
    vts_ranks: Dict[int, int] = {}
    vts_vals: Dict[int, float] = {}
    alive_map: Dict[int, bool] = {}
    for rk, (vv, pid) in enumerate(vts_entries, start=1):
        eff_rk = 6 if vv < 0.0 else rk
        vts_ranks[pid] = eff_rk
        vts_vals[pid] = round(max(0.0, vv), 4)
        alive_map[pid] = (vv >= 0.0)
    return vts_ranks, vts_vals, alive_map


def _estimate_empire_vts_proxy(emp_feat: np.ndarray) -> float:
    """Strict human-FoW real-economy, military-strength & solvency potential in `[0, 1]` (ZERO Wonder/Score gaming!).

    P1-1 Fix: Calibrated with full T0..T330 headroom so late-game empires NEVER saturate at 1.00 by T180,
    and removed asymmetric multi-war penalty that punished defending/counter-attacking!
    """
    cities = float(emp_feat[2])           # EF_CITIES_LOG: log1p(numCities) / 3.0 (~0.80 at 10 cities)
    pop = float(emp_feat[3])              # EF_POP_LOG: log1p(totalPop) / 5.0 (~1.00 at 150 pop)
    gold_log = float(emp_feat[4])         # EF_GOLD_LOG: log1p(max(0, treasury)) / 8.0
    gpt = float(emp_feat[5])              # EF_GPT_NORM: clamp(netGPT / 100.0, -2, 4)
    sci = float(emp_feat[6])              # EF_SCIENCE_LOG: log1p(netSciencePT) / 6.0 (~1.15 at 1000 sci)
    cult = float(emp_feat[7])             # EF_CULTURE_LOG: log1p(culturePT) / 6.0
    prod = float(emp_feat[9])             # EF_PROD_LOG: log1p(prodPT) / 6.0
    hap = float(emp_feat[10])             # EF_HAPPINESS_NORM: clamp(netHappiness / 20.0, -2, 3)
    mil_str = float(emp_feat[11])         # EF_MIL_STR_LOG: log1p(GetMilitaryMight()) / 10.0
    wrk_per_city = float(emp_feat[13])    # EF_NUM_WORKERS_NORM: numWorkers / max(1, numCities)
    techs = float(emp_feat[16])           # EF_NUM_TECHS_NORM: numTechs / 80.0
    trade_ratio = float(emp_feat[19])     # EF_TRADE_USED_RATIO: activeTR / maxTR
    supply_ratio = float(emp_feat[20])    # EF_SUPPLY_RATIO: unitsSupplied / unitSupplyCap

    # Smooth unhappiness penalty ONLY below -4 (hap = excess_happiness / 20.0 < -0.20)
    unhappy_pen = 0.22 * float(np.clip((-hap - 0.20) * 2.0, 0.0, 1.5))
    # Unbounded log bankruptcy penalty (fixes P0 saturation at -60 GPT so -60 -> -200 -> -746 GPT
    # keeps penalizing unit-maintenance bankruptcy spirals monotonically!)
    neg_gpt = max(0.0, -gpt * 100.0)
    # Smooth treasury factor (no abrupt discontinuity at gold_log == 0.35!)
    low_gold_w = float(np.clip((0.40 - gold_log) / 0.25, 0.0, 1.0))
    bankrupt_pen = (
        (0.24 * low_gold_w * math.log1p(neg_gpt / 25.0) if gpt < 0.0 else 0.0)
        + 0.06 * math.log1p(neg_gpt / 30.0)
    )
    # Astra P0-2 Fix (Zero-Dilution Productive Capacity):
    # Previously `wrk_per_city` subtracted -0.010 out of +0.014 when founding city #3 and gave 0.0 to a 3rd worker!
    # Recover monotonic total workers (`n_workers = wrk_per_city * n_cities`) so founding a city NEVER penalizes
    # workers and training workers 1..10 monotonically increases productive potential.
    n_cities = max(1.0, math.expm1(max(0.0, cities * 3.0)))
    n_workers = max(0.0, wrk_per_city * n_cities)
    workers_log = math.log1p(n_workers) / 2.5  # ~0.44 at 2 wrk, ~0.78 at 6 wrk, ~0.96 at 10 wrk
    worker_bloat_pen = 0.05 * float(np.clip(wrk_per_city - 2.2, 0.0, 2.0))
    supply_pen = 0.12 * float(np.clip(supply_ratio - 1.0, 0.0, 1.0))

    # Calibrated linear-headroom potential: ~0.12 (T10) -> ~0.38 (T100) -> ~0.62 (T200) -> ~0.88 (T330)
    raw = (
        0.17 * float(np.clip(cities / 1.0, 0.0, 1.2))
        + 0.13 * float(np.clip(pop / 1.15, 0.0, 1.2))
        + 0.23 * float(np.clip(sci / 1.25, 0.0, 1.25))
        + 0.04 * float(np.clip(cult / 1.15, 0.0, 1.2))
        + 0.13 * float(np.clip(prod / 1.20, 0.0, 1.2))
        + 0.13 * float(np.clip(techs, 0.0, 1.1))
        + 0.13 * float(np.clip(mil_str / 1.15, 0.0, 1.2))
        + 0.06 * float(np.clip(workers_log, 0.0, 1.2))
        + 0.04 * float(np.clip(trade_ratio, 0.0, 1.0))
        + 0.04 * float(np.clip(gpt * 1.5, -0.5, 1.0))
        + 0.03 * float(np.clip(hap, -1.0, 0.5))
        - unhappy_pen
        - bankrupt_pen
        - worker_bloat_pen
        - supply_pen
    )
    return float(np.clip(raw, 0.0, 1.0))


def _estimate_num_cities(world: CppWorldFrame) -> int:
    # Active Own City slots are 3..14 (12 slots); combine with [EMP] EF_CITIES_LOG = log1p(n)/3.0
    slot_cities = int(np.count_nonzero(world.mask[3:15]))
    c_log = float(world.feat[WORLD_SLOT_EMP, 2])
    ef_cities = int(round(math.expm1(max(0.0, c_log * 3.0)))) if c_log > 1e-4 else 0
    return max(1, slot_cities, ef_cities)


def _infer_plan_label(
    world: CppWorldFrame,
    win_type: int,
) -> int:
    if world.has_mem_plan and world.plan_probs is not None:
        if float(world.plan_probs.sum()) > 0.5 and float(np.max(world.plan_probs)) > 0.105:
            return int(np.argmax(world.plan_probs)) % N_PLANS
    # Clean heuristic-free fallback from terminal victory class / empire posture
    ef = world.feat[WORLD_SLOT_EMP]
    at_war = float(ef[15]) > 0.05
    if at_war:
        return 5  # Active War posture
    if win_type == 0:
        return 4  # Domination buildup
    if win_type == 1:
        return 1  # Science push
    if win_type == 2:
        return 2  # Culture push
    if win_type == 3:
        return 3  # Diplomatic push
    if world.turn < 80:
        return 0  # Early expansion
    return -1


def _is_high_leverage_micro(dec: CppDecisionFrame) -> bool:
    """Return True if a `SUB_SETTLER_WORKER` (9) or `SUB_UNIT_ORDER` (11) decision must be kept at 100%.

    Per Council 1/2 P0 hygiene:
      - 100% of combat attacks / city strikes / kills / enemy-targeting orders
      - 100% of settler founding / settle-site moves and worker improvement builds
    """
    k = dec.num_cands
    c = dec.chosen_idx
    if k <= 0 or c < 0 or c >= k:
        return False
    cf = dec.cand_feat[c]
    ptr = int(dec.cand_ptr[c])

    if dec.sub_id == 9:  # SUB_SETTLER_WORKER
        # Keep 100% of settler founding, settle-site moves (slots 58..61), and worker build/improve actions.
        # Only pure wait/skip idle candidates (near-zero action value & non-site target) are subsampled.
        if 58 <= ptr < 62:
            return True
        if float(cf[0]) > 0.25 or float(cf[2]) > 0.25 or float(cf[4]) > 0.25:
            return True
        return False

    if dec.sub_id == 11:  # SUB_UNIT_ORDER
        # Enemy city slots [15..22] or enemy/barb unit slots [46..57]
        if (15 <= ptr < 23) or (46 <= ptr < 58):
            return True
        # Combat damage / kill / city-attack signals from CivFullControlTeacher.h & CivFullControlSubsystems.h
        if float(cf[6]) > 0.01 or float(cf[11]) > 0.5 or float(cf[8]) > 0.5:
            return True
        # High-value attack / pillage / retreat actions
        if float(cf[0]) > 2.0 and float(cf[2]) >= 0.5:
            return True
        return False

    return True


def _is_wonder_production_choice(dec: CppDecisionFrame) -> bool:
    """Detect World Wonder production choices in `SUB_CITY_PRODUCTION` (sub_id == 1)."""
    if dec.sub_id != 1 or dec.chosen_idx < 0 or dec.chosen_idx >= dec.num_cands:
        return False
    c = dec.chosen_idx
    # In CivFullControlTeacher.h / CivFullControlSubsystems.h:
    #   ORDER_CONSTRUCT (building) has cand.sub_id == 1 -> cand_verb % 4 == 1
    #   cand_feat[12] = 1.0f for World Wonder, 0.5f for National Wonder, 0.0f otherwise
    verb_offset = int(dec.cand_verb[c]) % 4
    return verb_offset == 1 and float(dec.cand_feat[c, 12]) > 0.75


def cpp_fct1_files_to_bc_dataset(
    paths: Sequence[Union[str, os.PathLike[str]]],
    filter_meta_by_path: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    micro_keep_rate: float = 0.15,
    scrub_wonders: bool = True,
    *,
    seed: int = 42,
    seats: Optional[Sequence[int]] = None,
    allow_truncated: bool = False,
) -> PureCivFormerBCDataset:
    """Convert per-game C++ `.fct1` streams into a deduplicated `PureCivFormerBCDataset`.

    Applies Council 1/2 P0 hygiene:
      - Optionally scrubs games failing `t150_wonder_scrub_pass` (`T150_wonders > 2`) when
        `scrub_wonders=True` and metadata is provided.
      - Keeps 100% of all macro/strategic/city decisions (`sub_id not in {9, 11}`) +
        100% of combat attacks and settler/worker-build decisions + `micro_keep_rate`
        (default `15%`) of routine micro movement/idle decisions.
      - Computes clean epoch targets (`v_win`, `v_shape`, `final_rank`, `win_type`,
        `victory_clock`, `vts25`, `vts50`, `plan_label`, `num_cities`, `num_wonders`)
        ready to save with `pure_civformer_bc.write_fct1_shard(...)`.
    """
    rng = np.random.default_rng(int(seed))
    keep_rate = float(np.clip(micro_keep_rate, 0.0, 1.0))
    allowed_seats = set(int(s) for s in seats) if seats is not None else None

    all_epochs: List[WorldEpochRecord] = []
    all_decisions: List[DecisionRecord] = []
    next_game_id = 0

    for raw_path in paths:
        meta = _lookup_meta_for_path(raw_path, filter_meta_by_path)
        if scrub_wonders and meta is not None:
            scrub_pass = meta.get("t150_wonder_scrub_pass")
            t150_w = meta.get("T150_wonders")
            if scrub_pass is False or (t150_w is not None and int(t150_w) > 2):
                continue

        stream = read_cpp_fct1_stream(raw_path, allow_truncated=allow_truncated, seats=allowed_seats)
        if not stream.decisions or not stream.worlds:
            continue

        # Group worlds by seat to compute T+25 / T+50 future real-economy VTS targets
        worlds_by_seat: Dict[int, List[CppWorldFrame]] = {}
        for w in stream.worlds:
            worlds_by_seat.setdefault(w.seat, []).append(w)

        vts_timeline_by_seat: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for s_id, w_list in worlds_by_seat.items():
            # Deduplicate by turn (last snapshot of each turn)
            by_turn: Dict[int, float] = {}
            for w in w_list:
                by_turn[w.turn] = _estimate_empire_vts_proxy(w.feat[WORLD_SLOT_EMP])
            sorted_turns = np.array(sorted(by_turn.keys()), dtype=np.int64)
            sorted_vts = np.array([by_turn[int(t)] for t in sorted_turns], dtype=np.float32)
            vts_timeline_by_seat[s_id] = (sorted_turns, sorted_vts)

        # Assign distinct game_id per (file, seat) so train/val splits never leak across turns
        seat_to_game_id: Dict[int, int] = {}
        local_epoch_map: Dict[Tuple[int, int], int] = {}

        # Precompute per-seat outcome summaries
        seat_outcome_cache: Dict[int, Tuple[bool, int, int, int, float, int, int]] = {}
        present_seats = sorted({d.seat for d in stream.decisions})
        for s_id in present_seats:
            if allowed_seats is not None and s_id not in allowed_seats:
                continue
            oc = stream.outcome_by_seat.get(s_id)
            meta_matches_seat = meta is not None and (meta.get("seat") is None or int(meta["seat"]) == s_id)
            m_seat = meta if meta_matches_seat else None

            if oc is not None:
                won = bool(oc.won_flag)
            elif m_seat is not None and "won" in m_seat:
                won = bool(m_seat["won"])
            else:
                won = False

            max_t = max((w.turn for w in worlds_by_seat.get(s_id, [])), default=0)
            if oc is not None and oc.final_turn > 0:
                final_turn = int(oc.final_turn)
            elif m_seat is not None and m_seat.get("final_turn") is not None:
                final_turn = int(m_seat["final_turn"])
            else:
                final_turn = max(1, max_t)

            final_rank = _parse_final_rank(m_seat, oc, won)
            win_type = _parse_win_type(m_seat, oc)

            if m_seat is not None and m_seat.get("real_vts_no_wonders") is not None:
                real_vts = float(m_seat["real_vts_no_wonders"])
            elif oc is not None and math.isfinite(oc.real_vts):
                real_vts = float(oc.real_vts)
            else:
                real_vts = 0.0

            t150_wonders = int(m_seat.get("T150_wonders", 0)) if m_seat is not None else 0
            final_wonders = int(m_seat.get("final_wonders", t150_wonders)) if m_seat is not None else 0
            seat_outcome_cache[s_id] = (won, final_turn, final_rank, win_type, real_vts, t150_wonders, final_wonders)

        def _future_vts(s_id: int, cur_turn: int, horizon: int) -> float:
            tl = vts_timeline_by_seat.get(s_id)
            if tl is None or tl[0].size == 0:
                return -1.0
            turns_arr, vts_arr = tl
            target_t = cur_turn + horizon
            if target_t > int(turns_arr[-1]):
                return -1.0
            idx = int(np.searchsorted(turns_arr, target_t, side="left"))
            if idx >= turns_arr.size:
                return -1.0
            return float(vts_arr[idx])

        for dec in stream.decisions:
            if allowed_seats is not None and dec.seat not in allowed_seats:
                continue
            if dec.num_cands <= 0 or dec.chosen_idx < 0 or dec.chosen_idx >= dec.num_cands:
                continue
            if not (0 <= dec.sub_id < N_SUBSYSTEMS):
                continue

            # Council 1/2 P0 micro subsampling hygiene
            if dec.sub_id in (9, 11) and not _is_high_leverage_micro(dec):
                if keep_rate <= 0.0 or (keep_rate < 1.0 and float(rng.random()) >= keep_rate):
                    continue

            world = stream.get_world(dec.seat, dec.world_epoch_id)
            if world is None:
                continue

            key = (dec.seat, dec.world_epoch_id)
            ep_idx = local_epoch_map.get(key)
            if ep_idx is None:
                gid = seat_to_game_id.get(dec.seat)
                if gid is None:
                    gid = next_game_id
                    seat_to_game_id[dec.seat] = gid
                    next_game_id += 1

                won, final_turn, final_rank, win_type, real_vts, t150_w, final_w = seat_outcome_cache[dec.seat]
                dt_rem = max(0, final_turn - world.turn)
                term_sign = 1.0 if won else -1.0
                target_v_win = float(np.clip(term_sign * (GAMMA_WIN_TURN ** dt_rem), -1.25, 1.25))

                cur_proxy = _estimate_empire_vts_proxy(world.feat[WORLD_SLOT_EMP])
                # Centered shaping target in [-0.6, +0.6] blending local real-economy progress + final real_vts
                vts_term = float(np.tanh(real_vts / 50.0)) if abs(real_vts) > 1e-6 else (2.0 * cur_proxy - 1.0)
                target_v_shape = float(np.clip(0.35 * vts_term + 0.25 * (2.0 * cur_proxy - 1.0), -0.60, 0.60))

                target_clock = float(np.clip(dt_rem / 450.0, 0.0, 1.0)) if final_turn > 0 else -1.0
                vts25 = _future_vts(dec.seat, world.turn, 25)
                vts50 = _future_vts(dec.seat, world.turn, 50)
                plan_label = _infer_plan_label(world, win_type)
                num_cities = _estimate_num_cities(world)

                # Estimate wonders owned by this turn for per-decision wonder scrubbing
                if world.turn <= 150 and t150_w > 0:
                    est_wonders = int(round(t150_w * min(1.0, max(0.0, world.turn / 150.0))))
                elif final_w > 0 and final_turn > 0:
                    est_wonders = int(round(final_w * min(1.0, max(0.0, world.turn / float(final_turn)))))
                else:
                    est_wonders = 0

                ep_rec = WorldEpochRecord(
                    epoch_id=int(world.world_epoch_id),
                    game_id=int(gid),
                    turn=int(world.turn),
                    world_feat=world.feat.astype(np.float32, copy=True),
                    world_type=world.type_id.astype(np.int64, copy=True),
                    world_mask=world.mask.astype(bool, copy=True),
                    world_hex_qr=world.hex_qr.astype(np.int32, copy=True),
                    world_rel=world.rel_id.astype(np.uint8, copy=True),
                    target_v_win=target_v_win,
                    target_v_shape=target_v_shape,
                    target_rank=int(final_rank),
                    target_win_type=int(win_type),
                    target_clock=target_clock,
                    target_vts_t25=vts25,
                    target_vts_t50=vts50,
                    target_plan=int(plan_label),
                    num_cities=int(num_cities),
                    num_wonders_owned=int(est_wonders),
                    target_ent_aux=np.full((L_WORLD, N_ENTITY_AUX_TARGETS), -1, dtype=np.int8),
                )
                ep_idx = len(all_epochs)
                local_epoch_map[key] = ep_idx
                all_epochs.append(ep_rec)

            ep_ref = all_epochs[ep_idx]
            is_wonder = _is_wonder_production_choice(dec)
            all_decisions.append(
                DecisionRecord(
                    epoch_idx=ep_idx,
                    sub_id=int(dec.sub_id),
                    chosen_idx=int(dec.chosen_idx),
                    cand_feat=dec.cand_feat.astype(np.float32, copy=True),
                    cand_verb=dec.cand_verb.astype(np.int64, copy=True) % N_VERBS,
                    cand_ptr=dec.cand_ptr.astype(np.int64, copy=True),
                    cand_rel_qr=dec.cand_rel_qr.astype(np.int32, copy=True),
                    act_feat=dec.act_feat.astype(np.float32, copy=True),
                    act_qr=dec.act_qr.astype(np.int32, copy=True),
                    is_wonder_choice=is_wonder,
                    return_lambda=float(ep_ref.target_v_win),
                    has_return=True,
                )
            )

    return PureCivFormerBCDataset(all_epochs, all_decisions)


# ============================================================================
# Live C++ <-> Python FCT1 Log-Prob Parity Verifier
# ============================================================================

def _cpp_exact_chosen_log_prob(
    logits_1d: np.ndarray,
    chosen_idx: int,
    temperature: float = 1.0,
    *,
    macro_eps: float = 0.0,
) -> float:
    """Replicate `CivFullControlCore.h` exact float64 softmax (+ optional uniform macro-eps mix) + clamped log_prob."""
    scores = np.asarray(logits_1d, dtype=np.float64)
    inv_temp = (1.0 / float(temperature)) if float(temperature) > 0.0 else 1.0
    z = (scores - float(np.max(scores))) * inv_temp
    z = np.clip(z, -60.0, 0.0)
    exps = np.exp(z)
    probs = exps / max(float(np.sum(exps)), 1e-30)
    eps = max(0.0, min(0.25, float(macro_eps or 0.0)))
    if eps > 0.0 and float(temperature) > 0.0 and len(probs) > 1:
        probs = (1.0 - eps) * probs + (eps / float(len(probs)))
    chosen_p = float(probs[int(chosen_idx)])
    return float(math.log(chosen_p if chosen_p > 1e-12 else 1e-12))


# Committed-plan ambiguity tolerance. It must sit below the 5e-5 log-prob parity bound: a looser
# value lets a raw plan that differs from the committed EMA plan by up to the tolerance feed
# [PLAN], which shifts log-probs by more than the bound (Bug #181, G15 centre, 4.8e-4 -> 1.2e-3).
PLAN_AMBIGUITY_TOL = 1e-5


def plan_blend_residual(rec: np.ndarray, prev: Optional[np.ndarray], fresh: np.ndarray) -> float:
    """Max abs error of explaining committed plan `rec` as `(1 - g) * prev + g * fresh`, g in [0, 1].

    Covers a held plan (g = 0), an exact fresh plan (g = 1) and the turn-boundary EMA blend.
    Without a previous committed plan only the fresh plan can explain `rec`.
    Diagnostic only: the stream omits world frames for epochs without recorded decisions, so a
    blend made in an unrecorded epoch leaves a residual (about 5e-4 on certified G8 streams).
    """
    rec = np.asarray(rec, dtype=np.float64)
    fresh = np.asarray(fresh, dtype=np.float64)
    if prev is None:
        return float(np.abs(rec - fresh).max())
    prev = np.asarray(prev, dtype=np.float64)
    step = fresh - prev
    denom = float(step @ step)
    g = 0.0 if denom <= 1e-18 else min(1.0, max(0.0, float((rec - prev) @ step) / denom))
    return float(np.abs(rec - (prev + g * step)).max())


@torch.no_grad()
def verify_live_fct1_logprob_parity(
    fct1_path: Union[str, os.PathLike[str]],
    model: nn.Module,
    max_decisions: int = 200,
    *,
    temperature: float = 1.0,
    macro_eps: float = 0.0,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Replay recorded world epochs + decisions from a C++ `.fct1` file through Python `model`
    (`PureCivFormer` or `DeepSetsPoolNet`) and verify recomputed `log_prob` against C++ `dec.log_prob`.

    Handles both live C++ multi-epoch GRU memory propagation (where `cache.mem` is updated on new turns
    and written as `mem_next` into the world frame) and single-epoch / custom-`mem_prev` synthetic streams.
    """
    stream = read_cpp_fct1_stream(fct1_path)
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    model.to(dev)

    d_mem = int(getattr(model, "d_mem", D_MEM))
    mem_by_seat: Dict[int, torch.Tensor] = {}
    last_turn_by_seat: Dict[int, Optional[int]] = {}
    encoded_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, CppWorldFrame]] = {}
    committed_plan_by_seat: Dict[int, np.ndarray] = {}
    plan_stats: Dict[str, float] = {"override_worlds": 0, "max_residual": 0.0}
    plan_tol = (
        float(PLAN_AMBIGUITY_TOL)
        if stream.header.feat_dtype == CPP_FCT1_DTYPE_FP32
        else max(float(PLAN_AMBIGUITY_TOL), 5e-4)
    )

    def _encode_seat_world(w: CppWorldFrame) -> torch.Tensor:
        key = (w.seat, w.world_epoch_id)
        if key in encoded_cache:
            return encoded_cache[key][0]

        mem_tracked = mem_by_seat.get(w.seat)
        if mem_tracked is None:
            mem_tracked = torch.zeros((1, d_mem), dtype=torch.float32, device=dev)

        wf_t = torch.from_numpy(w.feat).unsqueeze(0).to(dev)
        wt_t = torch.from_numpy(w.type_id.astype(np.int64)).unsqueeze(0).to(dev)
        wm_t = torch.from_numpy(w.mask).unsqueeze(0).to(dev)
        wqr_t = torch.from_numpy(w.hex_qr.astype(np.int64)).unsqueeze(0).to(dev)
        wrel_t = torch.from_numpy(w.rel_id.astype(np.int64)).unsqueeze(0).to(dev)
        eff_map_w = w.effective_map_w

        H_world, mem_next, plan_probs = model.encode_world(
            wf_t, wt_t, wm_t, wqr_t, wrel_t, mem_prev=mem_tracked, map_w=eff_map_w
        )

        # Resolve mem_prev vs mem_next and committed plan_probs (CIV5_FC_V24_PLAN_PERSIST=1)
        # unambiguously when world frame includes (mem, plan_probs).
        used_mem_prev = mem_tracked
        if w.has_mem_plan and w.mem is not None and w.plan_probs is not None:
            rec_plan = torch.from_numpy(w.plan_probs).unsqueeze(0).to(dev)
            rec_mem = torch.from_numpy(w.mem).unsqueeze(0).to(dev)
            plan_err_tracked = float((plan_probs - rec_plan).abs().max().item())
            fresh_candidates = [plan_probs]
            if plan_err_tracked > plan_tol:
                # Stream may have started mid-game or recorded mem_prev directly; test rec_mem as mem_prev
                H_alt, mem_next_alt, plan_alt = model.encode_world(
                    wf_t, wt_t, wm_t, wqr_t, wrel_t, mem_prev=rec_mem, map_w=eff_map_w
                )
                plan_err_alt = float((plan_alt - rec_plan).abs().max().item())
                fresh_candidates.append(plan_alt)
                if plan_err_alt < plan_err_tracked:
                    H_world, mem_next, plan_probs = H_alt, mem_next_alt, plan_alt
                    used_mem_prev = rec_mem
                    plan_err_tracked = plan_err_alt
                # Under CIV5_FC_V24_PLAN_PERSIST=1, C++ feeds the committed multi-turn plan_probs
                # into the [PLAN] token while recording that exact committed vector in w.plan_probs
                # and exact pre-GRU cache.mem_prev_used in w.mem (Bug #71).
                if plan_err_tracked > plan_tol:
                    # The recorded plan is trusted as [PLAN] input only if the Python plan head explains it.
                    prev_plan = committed_plan_by_seat.get(w.seat)
                    plan_stats["override_worlds"] += 1
                    plan_stats["max_residual"] = max(
                        plan_stats["max_residual"],
                        min(plan_blend_residual(w.plan_probs, prev_plan, f[0].detach().cpu().numpy()) for f in fresh_candidates),
                    )
                    try:
                        H_ov, mem_next_ov, plan_ov = model.encode_world(
                            wf_t,
                            wt_t,
                            wm_t,
                            wqr_t,
                            wrel_t,
                            mem_prev=rec_mem,
                            map_w=eff_map_w,
                            plan_probs_override=rec_plan,
                        )
                        H_world, mem_next, plan_probs = H_ov, mem_next_ov, plan_ov
                        used_mem_prev = rec_mem
                    except TypeError:
                        pass

            committed_plan_by_seat[w.seat] = np.array(w.plan_probs, dtype=np.float64)

            # Decide whether C++ called EncodeWorld with update_turn_mem=true or false,
            # while keeping full FP32 `mem_next` / `used_mem_prev` to avoid FP16 drift across turns!
            err_after = float((mem_next - rec_mem).abs().max().item())
            err_before = float((used_mem_prev - rec_mem).abs().max().item())
            if err_after <= err_before:
                mem_by_seat[w.seat] = mem_next
            else:
                mem_by_seat[w.seat] = used_mem_prev
        else:
            prev_t = last_turn_by_seat.get(w.seat)
            if prev_t is None or prev_t != w.turn:
                mem_by_seat[w.seat] = mem_next
            else:
                mem_by_seat[w.seat] = used_mem_prev

        last_turn_by_seat[w.seat] = w.turn
        encoded_cache[key] = (H_world, w)
        return H_world

    # Pre-encode worlds in stream order only up to what decisions need, while preserving exact turn order
    world_order_cursor = 0
    diffs: List[float] = []
    worst_diff = -1.0
    worst_info: Dict[str, Any] = {
        "worst_decision_idx": -1,
        "worst_sub_id": -1,
        "worst_py_log_prob": 0.0,
        "worst_cpp_log_prob": 0.0,
    }

    try:
        for dec_idx, dec in enumerate(stream.decisions):
            if len(diffs) >= int(max_decisions):
                break
            if dec.is_teacher:
                continue
            if dec.num_cands <= 0 or dec.chosen_idx < 0 or dec.chosen_idx >= dec.num_cands:
                continue

            target_w_idx = stream.world_index_by_seat_epoch.get((dec.seat, dec.world_epoch_id))
            if target_w_idx is None:
                continue

            # Ensure all prior worlds up to target_w_idx are encoded in chronological order
            while world_order_cursor <= target_w_idx:
                _encode_seat_world(stream.worlds[world_order_cursor])
                world_order_cursor += 1

            H_world, w = encoded_cache[(dec.seat, dec.world_epoch_id)]
            wm_t = torch.from_numpy(w.mask).unsqueeze(0).to(dev)
            wqr_t = torch.from_numpy(w.hex_qr.astype(np.int64)).unsqueeze(0).to(dev)
            act_feat_t = torch.from_numpy(dec.act_feat).unsqueeze(0).to(dev)
            act_qr_t = torch.from_numpy(dec.act_qr.astype(np.int64)).unsqueeze(0).to(dev)
            sub_id_t = torch.tensor([dec.sub_id], dtype=torch.long, device=dev)
            cand_feat_t = torch.from_numpy(dec.cand_feat).unsqueeze(0).to(dev)
            cand_verb_t = torch.from_numpy(dec.cand_verb.astype(np.int64)).unsqueeze(0).to(dev)
            cand_ptr_t = torch.from_numpy(dec.cand_ptr.astype(np.int64)).unsqueeze(0).to(dev)
            cand_rel_t = torch.from_numpy(dec.cand_rel_qr.astype(np.int64)).unsqueeze(0).to(dev)
            cand_mask_t = torch.ones((1, dec.num_cands), dtype=torch.bool, device=dev)

            logits = model.score_actions(
                H_world=H_world,
                world_mask=wm_t,
                world_hex_qr=wqr_t,
                act_feat=act_feat_t,
                act_qr=act_qr_t,
                sub_id=sub_id_t,
                cand_feat=cand_feat_t,
                cand_verb=cand_verb_t,
                cand_ptr=cand_ptr_t,
                cand_rel_qr=cand_rel_t,
                cand_mask=cand_mask_t,
                map_w=w.effective_map_w,
            )
            logits_np = logits[0].detach().cpu().numpy()
            eff_macro_eps = float(macro_eps) if int(dec.sub_id) in (0, 1, 3) else 0.0
            py_lp = _cpp_exact_chosen_log_prob(
                logits_np,
                dec.chosen_idx,
                temperature=temperature,
                macro_eps=eff_macro_eps,
            )
            diff = abs(py_lp - float(dec.log_prob))
            diffs.append(diff)
            if diff > worst_diff:
                worst_diff = diff
                worst_info = {
                    "worst_decision_idx": dec_idx,
                    "worst_sub_id": int(dec.sub_id),
                    "worst_py_log_prob": float(py_lp),
                    "worst_cpp_log_prob": float(dec.log_prob),
                }
    finally:
        if was_training:
            model.train()

    n_checked = len(diffs)
    return {
        "max_abs_diff": float(max(diffs)) if n_checked > 0 else 0.0,
        "mean_abs_diff": float(sum(diffs) / n_checked) if n_checked > 0 else 0.0,
        "n_checked": n_checked,
        "feat_dtype": stream.header.dtype_name,
        "plan_override_worlds": int(plan_stats["override_worlds"]),
        "plan_commit_max_residual": float(plan_stats["max_residual"]),
        **worst_info,
    }


# ============================================================================
# RL Trajectory Bridge (`cpp_fct1_to_rl_trajectory` -> `fc_rl_learner.py`)
# ============================================================================

def _empty_rl_trajectory(
    *,
    map_w: int = 0,
    compact_world: bool = False,
    pack_world_rel: bool = True,
) -> Dict[str, Any]:
    if compact_world:
        rel_arr = (
            np.full((0, _REL_PACKED_BYTES), 0xFF, dtype=np.uint8)
            if pack_world_rel
            else np.full((0, L_WORLD, L_WORLD), 3, dtype=np.uint8)
        )
        return {
            "world_table": {
                "world_feat": np.zeros((0, L_WORLD, D_WORLD_IN), dtype=np.float16),
                "world_type": np.zeros((0, L_WORLD), dtype=np.uint8),
                "world_mask": np.zeros((0, L_WORLD), dtype=np.uint8),
                "world_hex_qr": np.full((0, L_WORLD, 2), -1, dtype=np.int16),
                "world_rel": rel_arr,
                "mem_prev": np.zeros((0, D_MEM), dtype=np.float16),
            },
            "world_row_idx": np.zeros((0,), dtype=np.int32),
            "map_w": int(map_w),
            "act_feat": np.zeros((0, D_ACT_IN), dtype=np.float16),
            "act_qr": np.full((0, 2), -1, dtype=np.int16),
            "sub_id": np.zeros((0,), dtype=np.int64),
            "domain_id": np.zeros((0,), dtype=np.int64),
            "cand_feat": np.zeros((0, 1, D_CAND_IN), dtype=np.float16),
            "cand_verb": np.zeros((0, 1), dtype=np.uint8),
            "cand_ptr": np.full((0, 1), -1, dtype=np.int8),
            "cand_rel_qr": np.full((0, 1, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int16),
            "cand_mask": np.zeros((0, 1), dtype=bool),
            "action_idx": np.zeros((0,), dtype=np.int64),
            "old_log_probs": np.zeros((0,), dtype=np.float32),
            "turns": np.zeros((0,), dtype=np.int64),
            "traj_ids": np.zeros((0,), dtype=np.int64),
            "rewards_win": np.zeros((0,), dtype=np.float32),
            "rewards_shape": np.zeros((0,), dtype=np.float32),
            "dones": np.zeros((0,), dtype=bool),
            "truncated": np.zeros((0,), dtype=bool),
            "policy_lag": np.zeros((0,), dtype=np.int64),
            "delta_local": np.zeros((0,), dtype=np.float32),
            "seats": np.zeros((0,), dtype=np.int64),
            "world_epoch_id": np.zeros((0,), dtype=np.int64),
            "victory_type": np.full((0,), -1, dtype=np.int64),
            "engine_won": np.zeros((0,), dtype=bool),
        }
    return {
        "world_feat": np.zeros((0, L_WORLD, D_WORLD_IN), dtype=np.float32),
        "world_type": np.zeros((0, L_WORLD), dtype=np.int64),
        "world_mask": np.zeros((0, L_WORLD), dtype=bool),
        "world_hex_qr": np.full((0, L_WORLD, 2), -1, dtype=np.int64),
        "world_rel": np.full((0, L_WORLD, L_WORLD), 3, dtype=np.uint8),
        "mem_prev": np.zeros((0, D_MEM), dtype=np.float32),
        "map_w": int(map_w),
        "act_feat": np.zeros((0, D_ACT_IN), dtype=np.float32),
        "act_qr": np.full((0, 2), -1, dtype=np.int64),
        "sub_id": np.zeros((0,), dtype=np.int64),
        "domain_id": np.zeros((0,), dtype=np.int64),
        "cand_feat": np.zeros((0, 1, D_CAND_IN), dtype=np.float32),
        "cand_verb": np.zeros((0, 1), dtype=np.int64),
        "cand_ptr": np.full((0, 1), -1, dtype=np.int64),
        "cand_rel_qr": np.full((0, 1, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int64),
        "cand_mask": np.zeros((0, 1), dtype=bool),
        "action_idx": np.zeros((0,), dtype=np.int64),
        "old_log_probs": np.zeros((0,), dtype=np.float32),
        "turns": np.zeros((0,), dtype=np.int64),
        "traj_ids": np.zeros((0,), dtype=np.int64),
        "rewards_win": np.zeros((0,), dtype=np.float32),
        "rewards_shape": np.zeros((0,), dtype=np.float32),
        "dones": np.zeros((0,), dtype=bool),
        "truncated": np.zeros((0,), dtype=bool),
        "policy_lag": np.zeros((0,), dtype=np.int64),
        "delta_local": np.zeros((0,), dtype=np.float32),
        "seats": np.zeros((0,), dtype=np.int64),
        "world_epoch_id": np.zeros((0,), dtype=np.int64),
        "victory_type": np.full((0,), -1, dtype=np.int64),
        "engine_won": np.zeros((0,), dtype=bool),
    }


def cpp_fct1_to_rl_trajectory(
    path: _FCT1Source,
    *,
    seat: Optional[int] = None,
    traj_id_offset: int = 0,
    policy_lag: int = 0,
    include_teacher: bool = False,
    allow_truncated: bool = False,
    external_rank_by_seat: Optional[Mapping[int, int]] = None,
    external_won_by_seat: Optional[Mapping[int, bool]] = None,
    external_vts_by_seat: Optional[Mapping[int, float]] = None,
    external_alive_by_seat: Optional[Mapping[int, bool]] = None,
    subsample_routine_prob: Optional[float] = None,
    max_routine_micro: int = 512,
    max_routine_sw: int = 256,
    max_seats_to_keep: Optional[int] = None,
    subsample_seed: int = 0,
    compact_world: bool = False,
    pack_world_rel: bool = True,
) -> Dict[str, Any]:
    """Convert a single C++ `.fct1` file or in-memory bytes buffer into a rollout dict for `fc_rl_learner.py`.

    Accepts file paths AND direct in-memory `bytes` / `bytearray` / `memoryview` / `io.BytesIO`
    (eliminating `/dev/shm` tempfile write+reread!). Skips unpacking `rel_id[64][64]` for
    discarded seats and dropped epochs.

    When `compact_world=True`, stores unique world frames ONCE in `world_table[U_epochs]`
    (`world_feat` fp16, `world_type` uint8, `world_mask` uint8, `world_hex_qr` int16,
    `world_rel` packed 2-bit uint8 or `[U,L,L]` uint8, `mem_prev` fp16) + `world_row_idx`
    (`int32[N_keep]`) alongside compact candidate dtypes (`cand_verb` uint8, `cand_ptr` int16 for variable worlds or int8 for legacy,
    `cand_rel_qr` int16, `cand_feat` fp16) — shrinking RAM ~10x–30x!
    """
    seat_filter = [int(seat)] if seat is not None else None
    stream = read_cpp_fct1_stream(
        path,
        allow_truncated=allow_truncated,
        seats=seat_filter,
        unpack_rel=False,
    )

    # Filter valid decisions and group by seat in chronological order
    # Blocker #2 Fix: Strictly reject any RL episode containing a non-neural fallback (origin_code != 1)!
    by_seat: Dict[int, List[Tuple[CppDecisionFrame, CppWorldFrame]]] = {}
    for dec in stream.decisions:
        if seat is not None and dec.seat != int(seat):
            continue
        if (not include_teacher) and dec.is_teacher:
            continue
        if (not include_teacher) and int(dec.origin_code) != 1:
            raise ValueError(
                f"Rejected RL episode containing non-neural fallback decision "
                f"(origin_code={dec.origin_code}, seat={dec.seat}, turn={dec.turn}, sub={dec.sub_id})"
            )
        if dec.num_cands <= 0 or dec.chosen_idx < 0 or dec.chosen_idx >= dec.num_cands:
            continue
        w = stream.get_world(dec.seat, dec.world_epoch_id)
        if w is None:
            continue
        by_seat.setdefault(dec.seat, []).append((dec, w))

    # P0-A Fix (GPT-6.2-Astra Autopsy): Draw max_seats_to_keep seats UNIFORMLY AT RANDOM before reading outcomes!
    # Never force-keep Rank-1 (which 3x-oversampled winners and discarded 80% of losing bankruptcy trajectories!).
    if max_seats_to_keep is not None and len(by_seat) > int(max_seats_to_keep):
        seat_keys = sorted(by_seat.keys())
        rng_s = np.random.default_rng(int(subsample_seed) ^ 0x5EA7)
        k_pick = min(int(max_seats_to_keep), len(seat_keys))
        picked_seats = [int(x) for x in rng_s.choice(seat_keys, size=k_pick, replace=False)]
        by_seat = {s: by_seat[s] for s in sorted(picked_seats)}

    ordered_pairs: List[Tuple[int, CppDecisionFrame, CppWorldFrame]] = []
    seat_slices: List[Tuple[int, int, int]] = []  # (seat_id, start_idx, end_idx)
    for s_id in sorted(by_seat.keys()):
        start = len(ordered_pairs)
        for dec, w in by_seat[s_id]:
            ordered_pairs.append((s_id, dec, w))
        seat_slices.append((s_id, start, len(ordered_pairs)))

    n_steps = len(ordered_pairs)
    if n_steps == 0:
        return _empty_rl_trajectory(map_w=0, compact_world=compact_world, pack_world_rel=pack_world_rel)

    # Lightweight Pass 1: compute turn-boundary PBRS shaping, terminal rewards, domains, and optional
    # pre-expansion micro subsampling BEFORE allocating world & candidate tensors!
    map_w = ordered_pairs[0][2].effective_map_w
    sub_all = np.zeros((n_steps,), dtype=np.int64)
    dom_all = np.zeros((n_steps,), dtype=np.int64)
    turns_all = np.zeros((n_steps,), dtype=np.int64)
    tids_all = np.zeros((n_steps,), dtype=np.int64)
    rw_all = np.zeros((n_steps,), dtype=np.float32)
    rs_all = np.zeros((n_steps,), dtype=np.float32)
    dloc_all = np.zeros((n_steps,), dtype=np.float32)
    dones_all = np.zeros((n_steps,), dtype=bool)
    trunc_all = np.zeros((n_steps,), dtype=bool)
    vtype_all = np.full((n_steps,), -1, dtype=np.int64)
    eng_won_all = np.zeros((n_steps,), dtype=bool)
    hl_all = np.zeros((n_steps,), dtype=bool)

    for seat_ord, (s_id, start, end) in enumerate(seat_slices):
        tid = int(traj_id_offset) + seat_ord
        prev_turn_seen: Optional[int] = None
        prev_turn_first_idx: Optional[int] = None
        prev_pot: Optional[float] = None
        apollo_done_s = False
        ss_parts_added_s = 0

        oc = stream.outcome_by_seat.get(s_id)
        vt_seat = int(oc.victory_type) if oc is not None else -1

        for idx in range(start, end):
            _, dec, w = ordered_pairs[idx]
            sub_clamped = int(dec.sub_id) % N_SUBSYSTEMS
            sub_all[idx] = sub_clamped
            dom_all[idx] = SUBSYSTEM_TO_RL_DOMAIN_ID[sub_clamped]
            turns_all[idx] = int(dec.turn)
            tids_all[idx] = tid
            vtype_all[idx] = vt_seat

            # P0-3 Fix: Key hl_all strictly on STATE / LEGAL-ACTION AVAILABILITY (NEVER on chosen_idx!)
            # so attacking/founding vs retreating/skipping in the EXACT same state have IDENTICAL inclusion prob
            # (eliminating the 7x-50x action-selection passivity bias!).
            k_n = int(dec.num_cands)
            c_verbs = dec.cand_verb[:k_n]
            c_feats = dec.cand_feat[:k_n]
            if sub_clamped == 1 and not apollo_done_s:
                # Monotonic engine-completion detector (ZERO queue-churn possible):
                # UNIT_SS_* (verb==4, feat[12]==1.0) ONLY becomes legal after PROJECT_APOLLO_PROGRAM completes!
                if bool(np.any((c_verbs == 4) & (c_feats[:, 12] > 0.75))):
                    apollo_done_s = True
            elif sub_clamped == 9:
                # Settler/Worker: retain 100% of states where Found/MoveSite/Retreat (36/37/38) is legal for Settler
                # OR Worker build/retreat under threat!
                is_settler_actor = (float(dec.act_feat[2]) > 0.5)
                has_hl_sw = bool(np.any((c_verbs == 36) | (c_verbs == 38))) or (
                    is_settler_actor and bool(np.any(c_verbs == 37))
                )
                if has_hl_sw:
                    hl_all[idx] = True
            elif sub_clamped == 11:
                # Unit Order: retain 100% of states where ANY Attack/Pillage (44..47), Goody/Capture,
                # OR low-HP survival (<40% HP: act_feat[5] < 0.40) is present!
                has_combat_legal = bool(np.any((c_verbs >= 44) & (c_verbs <= 47)))
                has_special_legal = bool(np.any((c_feats[:, 9] > 0.5) | (c_feats[:, 10] > 0.5)))
                is_low_hp = (float(dec.act_feat[0]) > 0.5 and float(dec.act_feat[5]) < 0.40)
                if has_combat_legal or has_special_legal or is_low_hp:
                    hl_all[idx] = True

            # Bounded local micro credit signal delta_local in [-0.20, +0.20] for decisive combat/capture/founding
            c_idx = int(dec.chosen_idx)
            cv = int(dec.cand_verb[c_idx])
            cf = dec.cand_feat[c_idx]
            if sub_clamped == 11:
                if cv in (44, 45, 46) and (float(cf[10]) > 0.5 or float(cf[11]) > 0.5):
                    # City capture or lethal enemy kill!
                    dloc_all[idx] = 0.15 if float(cf[10]) > 0.5 else 0.06
                elif cv == 60 and float(cf[9]) > 0.5:
                    # Goody hut collection
                    dloc_all[idx] = 0.04
            elif sub_clamped == 9 and cv == 36 and float(dec.act_feat[2]) > 0.5:
                # Settler actually founding a city!
                dloc_all[idx] = 0.10
            elif (
                sub_clamped == 14
                and cv == 59
                and float(cf[12]) > 0.75
                and 3.9 <= float(cf[0]) <= 4.15
                and 2.9 <= float(cf[2]) <= 3.15
            ):
                # True GP_SPACESHIP only (verb 59: feat[0]=4.0, feat[2]=3.0, feat[12]=1.0);
                # excludes GP_HURRY on World Wonders (9.8/4.0) and GP_SPACESHIP_TO_CAPITAL (verb 57).
                ss_parts_added_s = min(6, ss_parts_added_s + 1)

            # Astra P0-3 Fix: Exact discounted telescoping PBRS `gamma_shape^dt * Phi(s') - Phi(s)`
            # WITHOUT path-dependent cumulative clipping, including monotonic Space Victory milestones!
            if prev_turn_seen is None or dec.turn != prev_turn_seen:
                cur_pot = (
                    _estimate_empire_vts_proxy(w.feat[WORLD_SLOT_EMP])
                    + (0.12 if apollo_done_s else 0.0)
                    + 0.06 * float(ss_parts_added_s)
                )
                if prev_pot is not None and prev_turn_first_idx is not None:
                    dt_t = max(1, int(dec.turn) - int(prev_turn_seen))
                    rs_all[prev_turn_first_idx] = float((float(GAMMA_SHAPE_TURN) ** dt_t) * cur_pot - prev_pot)
                prev_pot = cur_pot
                prev_turn_seen = dec.turn
                prev_turn_first_idx = idx

        last_idx = end - 1
        ext_won = bool(external_won_by_seat.get(s_id, False)) if external_won_by_seat else False
        ext_alive = bool(external_alive_by_seat.get(s_id, True)) if external_alive_by_seat else True
        ext_rk = int(external_rank_by_seat[s_id]) if (external_rank_by_seat and s_id in external_rank_by_seat) else None
        dones_all[last_idx] = True
        # P0-6 + Anti-Wonder-Collusion Fix (v18_b):
        #   - On Turn-330 TIME (vt_code == 0): rank STRICTLY by unified Zero-Wonder Real-Empire VTS
        #     (ZERO Civ5 Wonder-Score override! Eliminated always -1.25 < surviving Rank-6 -1.00).
        #   - On Genuine Non-Time Victory (SPACE/DOM/CULT/DIPLO): +1.25..+1.60 (~7-8x higher than TIME Rk1!)
        #     using elapsed turns (fin_t - start_t) so --era late-era starts never produce negative speed bonus.
        _VTS_TIME_RANK_REWARD = {1: 0.20, 2: -0.05, 3: -0.25, 4: -0.50, 5: -0.75, 6: -1.00}
        if oc is not None:
            won_now = bool(oc.won_flag) or ext_won
            eng_won_all[last_idx] = won_now
            vt_code = int(oc.victory_type)
            is_time_end = (vt_code == 0)
            has_official_winner = won_now or (0 <= vt_code < 10)
            if is_time_end:
                if not ext_alive:
                    rw_all[last_idx] = -1.25
                    trunc_all[last_idx] = False
                elif ext_rk is not None:
                    rk_clamped = max(1, min(6, ext_rk))
                    rw_all[last_idx] = float(_VTS_TIME_RANK_REWARD[rk_clamped])
                    trunc_all[last_idx] = False
                else:
                    # Astra P0-5 Fix: NEVER fall back to Civ 5 Wonder-Score `won_now` on TIME when VTS rank is missing!
                    rw_all[last_idx] = 0.0
                    trunc_all[last_idx] = True
            elif won_now:
                # Genuine Non-Time Official Victory (SPACE/DOM/CULT/DIPLO) using absolute final_turn
                # so Turn-0 and midgame save-fork arms receive BIT-IDENTICAL rewards for identical wins!
                fin_t = max(1, int(oc.final_turn))
                speed_bonus = 0.35 * float(np.clip(1.0 - float(fin_t) / 330.0, 0.0, 1.0))
                rw_all[last_idx] = float(1.25 + speed_bonus)
                trunc_all[last_idx] = False
            elif has_official_winner:
                rw_all[last_idx] = -1.25 if not ext_alive else -1.00
                trunc_all[last_idx] = False
            elif not ext_alive:
                rw_all[last_idx] = -1.25
                trunc_all[last_idx] = False
            else:
                rw_all[last_idx] = 0.0
                trunc_all[last_idx] = True
        else:
            # Astra P0-5 Fix: Missing FCT1 outcome -> never award +1.00 for unverified victory type (could be TIME score!).
            if not ext_alive:
                rw_all[last_idx] = -1.25
                trunc_all[last_idx] = False
            else:
                rw_all[last_idx] = 0.0
                trunc_all[last_idx] = True

    eff_counts_total: Optional[np.ndarray] = None
    if subsample_routine_prob is not None:
        from .fc_rl_ops import subsample_trajectory_micro  # local import avoids circularity

        must_keep = dones_all | trunc_all | (np.abs(rw_all) > 1e-6) | (np.abs(rs_all) > 1e-6) | hl_all
        rng = np.random.default_rng(int(subsample_seed))
        keep_parts: List[np.ndarray] = []
        eff_counts_total = np.zeros((14,), dtype=np.float32)
        for _s_id, start, end in seat_slices:
            if end <= start:
                continue
            sub = subsample_trajectory_micro(
                dom_all[start:end],
                is_high_leverage=must_keep[start:end],
                routine_keep_prob=float(subsample_routine_prob),
                max_routine_micro=int(max_routine_micro),
                max_routine_sw=int(max_routine_sw),
                rng=rng,
            )
            keep_parts.append(start + np.asarray(sub["keep_indices"], dtype=np.int64))
            ec = np.asarray(sub["effective_domain_counts"], dtype=np.float32)
            eff_counts_total[: min(len(ec), 14)] += ec[: min(len(ec), 14)]
        keep_indices = np.sort(np.concatenate(keep_parts, axis=0)) if keep_parts else np.zeros((0,), dtype=np.int64)
    else:
        keep_indices = np.arange(n_steps, dtype=np.int64)

    n_keep = int(keep_indices.size)
    if n_keep == 0:
        return _empty_rl_trajectory(map_w=int(map_w), compact_world=compact_world, pack_world_rel=pack_world_rel)

    # Pad retained frames to their largest bucket. Packed relation matrices
    # need row padding too: the stride of a 64-token frame differs from 192.
    width = max(len(ordered_pairs[int(i)][2].type_id) for i in keep_indices)
    k_max = max(ordered_pairs[int(orig_idx)][1].num_cands for orig_idx in keep_indices)
    action_idx = np.zeros((n_keep,), dtype=np.int64)
    old_log_probs = np.zeros((n_keep,), dtype=np.float32)
    policy_lag_arr = np.full((n_keep,), int(policy_lag), dtype=np.int64)
    seats_arr = np.zeros((n_keep,), dtype=np.int64)
    world_epoch_arr = np.zeros((n_keep,), dtype=np.int64)

    if compact_world:
        # Compact Epoch-Indexed Pass 2: store each unique (seat, world_epoch_id) frame ONCE in
        # world_table[U] (fp16/uint8/int16/packed-rel) + world_row_idx[N_keep] (int32) + compact cands!
        epoch_key_to_row: Dict[Tuple[int, int], int] = {}
        unique_worlds: List[CppWorldFrame] = []
        world_row_idx = np.empty((n_keep,), dtype=np.int32)

        act_feat = np.zeros((n_keep, D_ACT_IN), dtype=np.float16)
        act_qr = np.full((n_keep, 2), -1, dtype=np.int16)
        cand_feat = np.zeros((n_keep, k_max, D_CAND_IN), dtype=np.float16)
        cand_verb = np.zeros((n_keep, k_max), dtype=np.uint8)
        cand_ptr = np.full((n_keep, k_max), -1, dtype=np.int16 if stream.header.is_varlen else np.int8)
        cand_rel_qr = np.full((n_keep, k_max, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int16)
        cand_mask = np.zeros((n_keep, k_max), dtype=bool)

        for out_i, orig_idx_np in enumerate(keep_indices):
            orig_idx = int(orig_idx_np)
            s_id, dec, w = ordered_pairs[orig_idx]
            wkey = (int(s_id), int(dec.world_epoch_id))
            row = epoch_key_to_row.get(wkey)
            if row is None:
                row = len(unique_worlds)
                epoch_key_to_row[wkey] = row
                unique_worlds.append(w)
            world_row_idx[out_i] = row

            act_feat[out_i] = dec.act_feat.astype(np.float16, copy=False)
            act_qr[out_i] = dec.act_qr
            k = dec.num_cands
            cand_feat[out_i, :k] = dec.cand_feat.astype(np.float16, copy=False)
            if np.any(dec.cand_verb >= N_VERBS):
                raise ValueError(
                    f"Out-of-range cand_verb in FCT1 stream: max={int(dec.cand_verb.max())} N_VERBS={N_VERBS}"
                )
            cand_verb[out_i, :k] = dec.cand_verb
            cand_ptr[out_i, :k] = dec.cand_ptr
            cand_rel_qr[out_i, :k] = dec.cand_rel_qr
            cand_mask[out_i, :k] = True
            action_idx[out_i] = int(dec.chosen_idx)
            old_log_probs[out_i] = float(dec.log_prob)
            seats_arr[out_i] = int(s_id)
            world_epoch_arr[out_i] = int(dec.world_epoch_id)

        u_cnt = len(unique_worlds)
        batch_d_w = int(unique_worlds[0].feat.shape[1]) if u_cnt > 0 else D_WORLD_IN
        wt_feat = np.zeros((u_cnt, width, batch_d_w), dtype=np.float16)
        wt_type = np.zeros((u_cnt, width), dtype=np.uint8)
        wt_mask = np.zeros((u_cnt, width), dtype=np.uint8)
        wt_qr = np.full((u_cnt, width, 2), -1, dtype=np.int16)
        wt_rel = (
            np.full((u_cnt, width * width // 4), 0xFF, dtype=np.uint8)
            if pack_world_rel
            else np.full((u_cnt, width, width), 3, dtype=np.uint8)
        )
        wt_mem = np.zeros((u_cnt, D_MEM), dtype=np.float16)

        for u_i, w in enumerate(unique_worlds):
            n = len(w.type_id)
            wt_feat[u_i, :n] = w.feat
            wt_type[u_i, :n] = w.type_id
            wt_mask[u_i, :n] = w.mask
            wt_qr[u_i, :n] = w.hex_qr
            if pack_world_rel:
                packed = w.rel_packed
                if packed is None:
                    r = w.get_rel_id().reshape(-1, 4) & 0x03
                    packed = r[:, 0] | (r[:, 1] << 2) | (r[:, 2] << 4) | (r[:, 3] << 6)
                wt_rel[u_i].reshape(width, -1)[:n, :n // 4] = packed.reshape(n, -1)
            else:
                wt_rel[u_i, :n, :n] = w.get_rel_id()
            if w.has_mem_plan and w.mem is not None:
                wt_mem[u_i] = w.mem.astype(np.float16, copy=False)

        out_dict: Dict[str, Any] = {
            "world_table": {
                "world_feat": wt_feat,
                "world_type": wt_type,
                "world_mask": wt_mask,
                "world_hex_qr": wt_qr,
                "world_rel": wt_rel,
                "mem_prev": wt_mem,
            },
            "world_row_idx": world_row_idx,
            "map_w": int(map_w),
            "act_feat": act_feat,
            "act_qr": act_qr,
            "sub_id": np.ascontiguousarray(sub_all[keep_indices]),
            "domain_id": np.ascontiguousarray(dom_all[keep_indices]),
            "cand_feat": cand_feat,
            "cand_verb": cand_verb,
            "cand_ptr": cand_ptr,
            "cand_rel_qr": cand_rel_qr,
            "cand_mask": cand_mask,
            "action_idx": action_idx,
            "old_log_probs": old_log_probs,
            "turns": np.ascontiguousarray(turns_all[keep_indices]),
            "traj_ids": np.ascontiguousarray(tids_all[keep_indices]),
            "rewards_win": np.ascontiguousarray(rw_all[keep_indices]),
            "rewards_shape": np.ascontiguousarray(rs_all[keep_indices]),
            "dones": np.ascontiguousarray(dones_all[keep_indices]),
            "truncated": np.ascontiguousarray(trunc_all[keep_indices]),
            "policy_lag": policy_lag_arr,
            "delta_local": np.ascontiguousarray(dloc_all[keep_indices]),
            "seats": seats_arr,
            "world_epoch_id": world_epoch_arr,
            "victory_type": np.ascontiguousarray(vtype_all[keep_indices]),
            "engine_won": np.ascontiguousarray(eng_won_all[keep_indices]),
        }
        if eff_counts_total is not None:
            out_dict["effective_domain_counts"] = np.ascontiguousarray(eff_counts_total)
        return out_dict

    # Legacy dense Pass 2: Materialize dense per-step tensors ONLY for kept rows (unpacking each kept world rel ONCE!)
    dense_d_w = int(ordered_pairs[int(keep_indices[0])][2].feat.shape[1]) if n_keep > 0 else D_WORLD_IN
    world_feat = np.zeros((n_keep, width, dense_d_w), dtype=np.float32)
    world_type = np.zeros((n_keep, width), dtype=np.int64)
    world_mask = np.zeros((n_keep, width), dtype=bool)
    world_hex_qr = np.full((n_keep, width, 2), -1, dtype=np.int64)
    world_rel = np.full((n_keep, width, width), 3, dtype=np.uint8)
    mem_prev = np.zeros((n_keep, D_MEM), dtype=np.float32)

    act_feat = np.zeros((n_keep, D_ACT_IN), dtype=np.float32)
    act_qr = np.full((n_keep, 2), -1, dtype=np.int64)
    cand_feat = np.zeros((n_keep, k_max, D_CAND_IN), dtype=np.float32)
    cand_verb = np.zeros((n_keep, k_max), dtype=np.int64)
    cand_ptr = np.full((n_keep, k_max), -1, dtype=np.int64)
    cand_rel_qr = np.full((n_keep, k_max, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int64)
    cand_mask = np.zeros((n_keep, k_max), dtype=bool)

    rel_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for out_i, orig_idx_np in enumerate(keep_indices):
        orig_idx = int(orig_idx_np)
        s_id, dec, w = ordered_pairs[orig_idx]
        wkey = (int(s_id), int(dec.world_epoch_id))
        rel_unpacked = rel_cache.get(wkey)
        if rel_unpacked is None:
            rel_unpacked = w.get_rel_id()
            rel_cache[wkey] = rel_unpacked
        n = len(w.type_id)
        world_feat[out_i, :n] = w.feat
        world_type[out_i, :n] = w.type_id
        world_mask[out_i, :n] = w.mask
        world_hex_qr[out_i, :n] = w.hex_qr
        world_rel[out_i, :n, :n] = rel_unpacked
        if w.has_mem_plan and w.mem is not None:
            mem_prev[out_i] = w.mem
        act_feat[out_i] = dec.act_feat
        act_qr[out_i] = dec.act_qr
        k = dec.num_cands
        cand_feat[out_i, :k] = dec.cand_feat
        verbs_i = dec.cand_verb.astype(np.int64)
        if np.any((verbs_i < 0) | (verbs_i >= N_VERBS)):
            raise ValueError(f"Out-of-range cand_verb in FCT1 stream: min={verbs_i.min()} max={verbs_i.max()} N_VERBS={N_VERBS}")
        cand_verb[out_i, :k] = verbs_i
        cand_ptr[out_i, :k] = dec.cand_ptr.astype(np.int64)
        cand_rel_qr[out_i, :k] = dec.cand_rel_qr
        cand_mask[out_i, :k] = True
        action_idx[out_i] = int(dec.chosen_idx)
        old_log_probs[out_i] = float(dec.log_prob)
        seats_arr[out_i] = int(s_id)
        world_epoch_arr[out_i] = int(dec.world_epoch_id)

    out_dict = {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_rel": world_rel,
        "mem_prev": mem_prev,
        "map_w": int(map_w),
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": np.ascontiguousarray(sub_all[keep_indices]),
        "domain_id": np.ascontiguousarray(dom_all[keep_indices]),
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
        "action_idx": action_idx,
        "old_log_probs": old_log_probs,
        "turns": np.ascontiguousarray(turns_all[keep_indices]),
        "traj_ids": np.ascontiguousarray(tids_all[keep_indices]),
        "rewards_win": np.ascontiguousarray(rw_all[keep_indices]),
        "rewards_shape": np.ascontiguousarray(rs_all[keep_indices]),
        "dones": np.ascontiguousarray(dones_all[keep_indices]),
        "truncated": np.ascontiguousarray(trunc_all[keep_indices]),
        "policy_lag": policy_lag_arr,
        "delta_local": np.ascontiguousarray(dloc_all[keep_indices]),
        "seats": seats_arr,
        "world_epoch_id": world_epoch_arr,
        "victory_type": np.ascontiguousarray(vtype_all[keep_indices]),
        "engine_won": np.ascontiguousarray(eng_won_all[keep_indices]),
    }
    if eff_counts_total is not None:
        out_dict["effective_domain_counts"] = np.ascontiguousarray(eff_counts_total)
    return out_dict


def collate_rl_trajectories(
    items: Sequence[Mapping[str, Any]],
    *,
    cur_policy_ver: Optional[int] = None,
    actor_frozen: bool = False,
) -> Dict[str, Any]:
    """Collate a list of compact (`world_table` + `world_row_idx`) OR legacy dense trajectory dicts.

    Cleanly pads variable candidate dimension `K` to batch max `k_max`, offsets `traj_ids`,
    concatenates `world_table` tables while offsetting `world_row_idx`, and optionally
    recomputes `policy_lag` from `cur_policy_ver`.
    """
    if not items:
        return _empty_rl_trajectory(compact_world=False)
    is_compact = "world_table" in items[0]
    k_max = max(int(t["cand_feat"].shape[1]) for t in items)
    tid_offset = 0
    wt_offset = 0
    padded: Dict[str, List[np.ndarray]] = {}
    wt_parts: Dict[str, List[np.ndarray]] = {}
    eff_counts = np.zeros((14,), dtype=np.float64)
    has_eff_counts = False
    map_w = int(items[0].get("map_w", 66))

    _SKIP_KEYS = frozenset({"map_w", "effective_domain_counts", "ep_policy_version", "is_full_game", "engine_won", "world_table"})

    for t in items:
        if "effective_domain_counts" in t:
            has_eff_counts = True
            ec = np.asarray(t["effective_domain_counts"], dtype=np.float64)
            eff_counts[: min(len(ec), 14)] += ec[: min(len(ec), 14)]

        live_lag: Optional[int] = None
        if cur_policy_ver is not None:
            ep_pver = int(t.get("ep_policy_version", cur_policy_ver))
            live_lag = 0 if actor_frozen else max(0, int(cur_policy_ver) - ep_pver)

        tids = np.asarray(t["traj_ids"], dtype=np.int64)
        n_t = int(tids.max()) + 1 if tids.size > 0 else 0
        k_cur = int(t["cand_feat"].shape[1])
        pad_k = k_max - k_cur

        u_cur = 0
        if is_compact:
            wt = t["world_table"]
            u_cur = int(wt["world_feat"].shape[0])
            for wk, warr in wt.items():
                wt_parts.setdefault(wk, []).append(np.asarray(warr))

        for key, arr in t.items():
            if key in _SKIP_KEYS:
                continue
            a = np.asarray(arr)
            if key == "traj_ids":
                a = a + tid_offset
            elif key == "world_row_idx":
                a = a.astype(np.int32, copy=False) + np.int32(wt_offset)
            elif key == "policy_lag" and live_lag is not None:
                a = np.full_like(a, live_lag)
            elif pad_k > 0 and key == "cand_feat":
                a = np.pad(a, ((0, 0), (0, pad_k), (0, 0)), constant_values=0.0)
            elif pad_k > 0 and key == "cand_verb":
                a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=0)
            elif pad_k > 0 and key == "cand_ptr":
                a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=-1)
            elif pad_k > 0 and key == "cand_rel_qr":
                a = np.pad(a, ((0, 0), (0, pad_k), (0, 0)), constant_values=NON_SPATIAL_REL_SENTINEL)
            elif pad_k > 0 and key == "cand_mask":
                a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=False)
            padded.setdefault(key, []).append(a)

        tid_offset += max(1, n_t)
        wt_offset += u_cur

    batch: Dict[str, Any] = {k: np.concatenate(vs, axis=0) for k, vs in padded.items()}
    if is_compact:
        batch["world_table"] = {wk: np.concatenate(wvs, axis=0) for wk, wvs in wt_parts.items()}
    batch["map_w"] = map_w
    if has_eff_counts:
        batch["effective_domain_counts"] = eff_counts
    return batch


__all__ = [
    "BCDataset",
    "CPP_FCT1_MAGIC",
    "CPP_FCT1_VERSION",
    "CPP_FCT1_DTYPE_FP32",
    "CPP_FCT1_DTYPE_FP16",
    "FCT1_FRAME_WORLD",
    "FCT1_FRAME_DECISION",
    "FCT1_FRAME_OUTCOME",
    "SUBSYSTEM_TO_RL_DOMAIN_ID",
    "CppFCT1Header",
    "CppWorldFrame",
    "CppDecisionFrame",
    "CppOutcomeFrame",
    "CppFCT1Stream",
    "read_cpp_fct1_stream",
    "cpp_fct1_files_to_bc_dataset",
    "verify_live_fct1_logprob_parity",
    "compute_zero_wonder_vts_ranks",
    "cpp_fct1_to_rl_trajectory",
    "collate_rl_trajectories",
]
