#!/usr/bin/env python3
"""AlphaZero-Style Critical-Turning-Point & Value-Guided Beam Search (`scripts/fc_value_guided_search.py`).

Uses our learned FoW Value head (`V_win`) + right-censored `cap_risk_20t` head to:
  1. Pinpoint the exact top-K critical turning points in losing/stalling games via steepest
     value drop (`V[t] - V[t-w]`) and `cap_risk_20t` spikes (`find_critical_turning_points`),
     returning deduplicated turning-point windows separated by `>= min_gap_turns`.
  2. Run a 2-stage value-guided beam search (`ValueGuidedBeamSearch`):
       - Stage 1: short 15-turn probe across candidate plans (default: 32 open-ended plans)
         scored by composite FoW objective:
           `V_end - lambda_risk * cap_risk_end - lambda_bkr * max(0, delta_bankr)`
       - Stage 2: expand ONLY the top `beam_width` (default 4) surviving beams to full
         horizon (360T) across strictly disjoint confirmation RNG seeds for repeatability
         verification, cutting wasted CPU search rollouts by 5x-8x (`rollouts_saved_pct`).

Zero fake GPU simulator, 100% strict Seat-0 FoW (`cp_leak = 0`, `fow_violations = 0`).
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_native_32plan_pilot as pilot32  # noqa: E402
import run_discovery_wave_equal_budget as dw  # noqa: E402


FoWIntegrityError = pilot32.FoWIntegrityError
RngContaminationError = pilot32.RngContaminationError


# ============================================================================
# 1. Critical Turning-Point Detection (Steep ΔV Drop + cap_risk_20t Spike)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class CriticalTurningPoint:
    """One deduplicated critical turning point identified by Value drop / cap-risk spike."""

    rank: int
    index: int
    turn: int
    window_start_turn: int
    fork_turn: int
    v_before: float
    v_at: float
    delta_v: float
    cap_risk_before: float
    cap_risk_at: float
    cap_risk_spike: float
    criticality_score: float
    trigger_reason: str  # "value_drop" | "cap_risk_spike" | "combined"
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _to_1d_float_array(values: Any, name: str) -> np.ndarray:
    if hasattr(values, "detach"):
        arr = values.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    return arr


def _extract_trajectory_turns_and_meta(
    trajectory: Sequence[Any],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Extract sorted-order turn numbers and optional per-step metadata dicts from trajectory."""
    if isinstance(trajectory, np.ndarray):
        turns = trajectory.astype(np.int64, copy=False).reshape(-1)
        return turns, [{} for _ in range(int(turns.size))]

    turns_list: List[int] = []
    meta_list: List[Dict[str, Any]] = []
    for idx, item in enumerate(trajectory):
        if isinstance(item, Mapping):
            if "turn" not in item:
                raise ValueError(f"Trajectory mapping at index {idx} is missing required 'turn' key")
            turns_list.append(int(item["turn"]))
            meta_list.append({k: v for k, v in item.items() if k != "turn"})
        elif hasattr(item, "turn"):
            turns_list.append(int(getattr(item, "turn")))
            meta_list.append({})
        else:
            turns_list.append(int(item))
            meta_list.append({})
    return np.asarray(turns_list, dtype=np.int64), meta_list


def find_critical_turning_points(
    trajectory: Sequence[Any],
    value_preds: Sequence[float],
    cap_risk_preds: Optional[Sequence[float]] = None,
    *,
    top_k: int = 3,
    window: int = 10,
    min_gap_turns: int = 15,
    lead_offset_turns: int = 10,
    value_drop_weight: float = 1.0,
    cap_risk_spike_weight: float = 1.5,
    cap_risk_level_weight: float = 0.5,
    min_turn: int = 0,
) -> List[CriticalTurningPoint]:
    """Pinpoint the exact top-K critical turning points in a losing/stalling game.

    Identifies turns with the steepest value drop (`V[t] - V[t-w]`) and/or `cap_risk_20t`
    spike (`cap_risk[t] - cap_risk[t-w]`), deduplicated via greedy non-maximum suppression
    so every returned turning point is separated by `>= min_gap_turns`.

    Args:
        trajectory: Sequence of turn dicts (`{"turn": t, ...}`), objects with `.turn`,
            or turn integers aligned with `value_preds`.
        value_preds: Predicted FoW Value `V[t]` at each trajectory point.
        cap_risk_preds: Predicted `cap_risk_20t[t]` in `[0, 1]` (defaults to zeros if None).
        top_k: Maximum number of deduplicated turning points to return.
        window: Lookback window `w` (in game turns) for `ΔV = V[t] - V[t-w]` and `Δrisk`.
        min_gap_turns: Minimum separation in game turns between selected turning points.
        lead_offset_turns: Turns ahead of the turning point to set `fork_turn` for search.
        value_drop_weight: Weight on `max(0, -(V[t] - V[t-w]))`.
        cap_risk_spike_weight: Weight on `max(0, cap_risk[t] - cap_risk[t-w])`.
        cap_risk_level_weight: Weight on `max(0, cap_risk[t])`.
        min_turn: Ignore turning points strictly earlier than `min_turn`.

    Returns:
        List of up to `top_k` `CriticalTurningPoint` objects ordered by descending criticality.
    """
    k_req = int(top_k)
    if k_req < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    w_turns = int(window)
    if w_turns < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    gap = int(min_gap_turns)
    if gap < 1:
        raise ValueError(f"min_gap_turns must be >= 1, got {min_gap_turns}")

    turns, meta_list = _extract_trajectory_turns_and_meta(trajectory)
    n = int(turns.size)
    v_arr = _to_1d_float_array(value_preds, "value_preds")
    if v_arr.size != n:
        raise ValueError(f"value_preds length {v_arr.size} != trajectory length {n}")

    if cap_risk_preds is None:
        r_arr = np.zeros((n,), dtype=np.float64)
    else:
        r_arr = _to_1d_float_array(cap_risk_preds, "cap_risk_preds")
        if r_arr.size != n:
            raise ValueError(f"cap_risk_preds length {r_arr.size} != trajectory length {n}")

    if n < 2:
        return []

    # Sort chronologically if caller passed unsorted turns while preserving original index
    order = np.argsort(turns, kind="mergesort")
    t_s = turns[order]
    v_s = v_arr[order]
    r_s = np.clip(r_arr[order], 0.0, 1.0)
    first_turn = int(t_s[0])

    candidates: List[Tuple[float, int, int, float, float, float, float, float, float, str]] = []
    for pos in range(1, n):
        cur_t = int(t_s[pos])
        if cur_t < int(min_turn):
            continue
        if not (math.isfinite(float(v_s[pos])) and math.isfinite(float(r_s[pos]))):
            continue

        # Locate lookback index j < pos whose turn is closest to `cur_t - w_turns`
        target_t = cur_t - w_turns
        j = int(np.searchsorted(t_s[:pos], target_t, side="left"))
        if j >= pos:
            j = pos - 1
        elif j > 0 and abs(int(t_s[j - 1]) - target_t) <= abs(int(t_s[j]) - target_t):
            j = j - 1

        if not (math.isfinite(float(v_s[j])) and math.isfinite(float(r_s[j]))):
            continue

        v_before = float(v_s[j])
        v_at = float(v_s[pos])
        delta_v = v_at - v_before
        v_drop = max(0.0, -delta_v)

        r_before = float(r_s[j])
        r_at = float(r_s[pos])
        r_spike = max(0.0, r_at - r_before)

        v_term = float(value_drop_weight) * v_drop
        r_term = float(cap_risk_spike_weight) * r_spike + float(cap_risk_level_weight) * r_at
        score = v_term + r_term

        if v_term > 1e-6 and r_term > 1e-6 and min(v_term, r_term) >= 0.35 * max(v_term, r_term):
            reason = "combined"
        elif r_term > v_term:
            reason = "cap_risk_spike"
        else:
            reason = "value_drop"

        candidates.append(
            (score, pos, j, v_before, v_at, delta_v, r_before, r_at, r_spike, reason)
        )

    if not candidates:
        return []

    # Sort descending by criticality score (tie-break deterministically by earlier turn)
    candidates.sort(key=lambda c: (-c[0], int(t_s[c[1]])))

    selected: List[CriticalTurningPoint] = []
    selected_turns: List[int] = []
    for cand in candidates:
        score, pos, j, v_before, v_at, delta_v, r_before, r_at, r_spike, reason = cand
        cur_t = int(t_s[pos])
        if any(abs(cur_t - st) < gap for st in selected_turns):
            continue
        orig_idx = int(order[pos])
        win_start_t = int(t_s[j])
        fork_t = max(first_turn, cur_t - max(0, int(lead_offset_turns)))
        selected.append(
            CriticalTurningPoint(
                rank=len(selected) + 1,
                index=orig_idx,
                turn=cur_t,
                window_start_turn=win_start_t,
                fork_turn=fork_t,
                v_before=round(v_before, 6),
                v_at=round(v_at, 6),
                delta_v=round(delta_v, 6),
                cap_risk_before=round(r_before, 6),
                cap_risk_at=round(r_at, 6),
                cap_risk_spike=round(r_spike, 6),
                criticality_score=round(score, 6),
                trigger_reason=reason,
                metadata=dict(meta_list[orig_idx]),
            )
        )
        selected_turns.append(cur_t)
        if len(selected) >= k_req:
            break

    return selected


# ============================================================================
# 2. Real-Model FoW Value + cap_risk_20t Scorer (PureCivFormer)
# ============================================================================

def score_world_frames_with_model(
    model: Any,
    frames: Mapping[str, np.ndarray],
    *,
    device: Optional[str] = None,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run `PureCivFormer.encode_world` + critic/cap_risk heads on FoW world frames.

    Returns `(value_preds [N], cap_risk_preds [N])` in FP32 with zero privileged leakage.
    """
    import torch
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _unpack_rel_2bit_gpu

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    wf = np.asarray(frames["world_feat"], dtype=np.float32)
    n = int(wf.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    wt = np.asarray(frames["world_type"], dtype=np.uint8)
    wm = np.asarray(frames["world_mask"], dtype=np.bool_)
    wqr = np.asarray(frames["world_hex_qr"], dtype=np.int16)
    has_packed = "world_rel_packed" in frames
    wrel_raw = (
        np.asarray(frames["world_rel_packed"], dtype=np.uint8)
        if has_packed
        else np.asarray(frames["world_rel"], dtype=np.uint8)
    )
    mp = (
        np.asarray(frames["mem_prev"], dtype=np.float32)
        if "mem_prev" in frames
        else np.zeros((n, bm.D_MEM), dtype=np.float32)
    )
    mw_arr = np.asarray(frames["map_w"], dtype=np.int64) if "map_w" in frames else np.full((n,), 66, dtype=np.int64)
    map_w = int(np.bincount(np.maximum(mw_arr, 0)).argmax()) if n > 0 else 66

    was_train = model.training
    model.eval()
    v_out = np.empty((n,), dtype=np.float32)
    r_out = np.empty((n,), dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            wf_t = torch.from_numpy(wf[s:e]).to(dev)
            wt_t = torch.from_numpy(wt[s:e]).to(dev)
            wm_t = torch.from_numpy(wm[s:e]).to(dev)
            wqr_t = torch.from_numpy(wqr[s:e]).to(dev)
            wrel_t = (
                _unpack_rel_2bit_gpu(torch.from_numpy(wrel_raw[s:e]).to(dev))
                if has_packed
                else torch.from_numpy(wrel_raw[s:e]).to(dev)
            )
            mp_t = torch.from_numpy(mp[s:e]).to(dev)
            H_w, mem_n, _ = model.encode_world(
                wf_t, wt_t, wm_t, wqr_t,
                world_rel=wrel_t, mem_prev=mp_t, map_w=map_w, use_sdpa=True,
            )
            cr = model.compute_critic_and_aux(
                H_w, wm_t, mem_n,
                rl_critic_only=True,
                include_cap_risk=True,
                world_summary=getattr(model, "_last_pma_summary", None),
            )
            v_out[s:e] = cr["v_win"].float().cpu().numpy()
            r_out[s:e] = torch.sigmoid(cr["cap_risk_20t_logit"].float()).cpu().numpy()

    if was_train:
        model.train()
    return v_out, r_out


def extract_seat0_world_timeline_from_fct1(
    fct1_path: Union[str, Path],
    *,
    seat: int = 0,
) -> Dict[str, np.ndarray]:
    """Read Seat-0 per-turn world frames from a real `.fct1(.gz)` replay (strictly FoW)."""
    p = Path(fct1_path)
    raw = gzip.open(p, "rb").read() if str(p).endswith(".gz") else p.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < bm._HDR.size:
        raise ValueError(f"Truncated .fct1 file: {p}")
    magic, ver, dw_in, dc_in, fdtype, _ = bm._HDR.unpack_from(mv, 0)
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION:
        raise ValueError(f"Invalid .fct1 header in {p}: magic=0x{magic:08X} ver={ver}")

    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    pos = bm._HDR.size
    by_turn: Dict[int, Dict[str, Any]] = {}
    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size + bm._WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, w_seat, map_w, _mh, wrap_x, _na, has_mp, _ = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos + bm.L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * bm.D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + bm._WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break
            if int(w_seat) != int(seat):
                pos += bm._WORLD_FIXED_TAIL + feat_bytes + extra
                continue
            type_id = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos).copy()
            pos += bm.L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos) != 0).copy()
            pos += bm.L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=bm.L_WORLD * 2, offset=pos).reshape(bm.L_WORLD, 2).copy()
            pos += bm._HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=bm._REL_PACKED_BYTES, offset=pos).copy()
            pos += bm._REL_PACKED_BYTES
            feat = np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float32)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * bm.D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float32, copy=False).reshape(n_active, bm.D_WORLD_IN)
                pos += feat_bytes
            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float32)
            if has_mp != 0:
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float32).copy()
                pos += extra
            eff_mw = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            # Keep latest world snapshot per turn
            by_turn[int(turn)] = {
                "turn": int(turn),
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev,
                "map_w": eff_mw,
            }
        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                break
            _, _, _, _, _, num_cands, _, _, _, _, _, _, _ = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            pos += act_feat_bytes + cands_bytes
        elif ftype == bm.FCT1_FRAME_OUTCOME:
            pos += bm._OUTCOME.size
        else:
            break

    sorted_turns = sorted(by_turn.keys())
    if not sorted_turns:
        return {
            "turn": np.empty((0,), dtype=np.int64),
            "world_feat": np.empty((0, bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float32),
            "world_type": np.empty((0, bm.L_WORLD), dtype=np.uint8),
            "world_mask": np.empty((0, bm.L_WORLD), dtype=np.bool_),
            "world_hex_qr": np.empty((0, bm.L_WORLD, 2), dtype=np.int16),
            "world_rel_packed": np.empty((0, bm._REL_PACKED_BYTES), dtype=np.uint8),
            "mem_prev": np.empty((0, bm.D_MEM), dtype=np.float32),
            "map_w": np.empty((0,), dtype=np.int64),
        }

    return {
        "turn": np.asarray(sorted_turns, dtype=np.int64),
        "world_feat": np.stack([by_turn[t]["world_feat"] for t in sorted_turns], axis=0),
        "world_type": np.stack([by_turn[t]["world_type"] for t in sorted_turns], axis=0),
        "world_mask": np.stack([by_turn[t]["world_mask"] for t in sorted_turns], axis=0),
        "world_hex_qr": np.stack([by_turn[t]["world_hex_qr"] for t in sorted_turns], axis=0),
        "world_rel_packed": np.stack([by_turn[t]["world_rel_packed"] for t in sorted_turns], axis=0),
        "mem_prev": np.stack([by_turn[t]["mem_prev"] for t in sorted_turns], axis=0),
        "map_w": np.asarray([by_turn[t]["map_w"] for t in sorted_turns], dtype=np.int64),
    }


# ============================================================================
# 3. Two-Stage Value-Guided Beam Search (15T Probe -> Top-4 Full Horizon)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class BeamSearchConfig:
    """Configuration for 2-stage AlphaZero-style value-guided beam search."""

    probe_horizon_turns: int = 15
    full_horizon_turns: int = 360
    beam_width: int = 4
    probe_rng_seeds: Tuple[int, ...] = (101,)
    confirm_rng_seeds: Tuple[int, ...] = (201, 202)
    lambda_risk: float = 1.0
    lambda_bkr: float = 0.05
    min_confirm_margin: float = 0.05

    def validate(self) -> Dict[str, Any]:
        if int(self.probe_horizon_turns) < 1:
            raise ValueError(f"probe_horizon_turns must be >= 1, got {self.probe_horizon_turns}")
        if int(self.full_horizon_turns) <= int(self.probe_horizon_turns):
            raise ValueError(
                f"full_horizon_turns ({self.full_horizon_turns}) must exceed probe_horizon_turns ({self.probe_horizon_turns})"
            )
        if int(self.beam_width) < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if float(self.lambda_risk) < 0.0 or float(self.lambda_bkr) < 0.0:
            raise ValueError("lambda_risk and lambda_bkr must be >= 0")
        return pilot32.validate_rng_seed_disjointness(self.probe_rng_seeds, self.confirm_rng_seeds)


@dataclasses.dataclass(frozen=True)
class ProbeRolloutResult:
    """FoW telemetry from a Stage-1 short probe rollout (e.g. 15 turns)."""

    plan_key: str
    plan_id: int
    rng_seed: int
    horizon_turns: int
    v_end: float
    cap_risk_end: float
    bankrupt_turns: int
    cp_leak: int = 0
    fow_violations: int = 0
    end_turn: int = 0
    fct1_path: Optional[str] = None
    wall_s: float = 0.0

    def assert_clean_fow(self) -> None:
        if int(self.cp_leak) != 0 or int(self.fow_violations) != 0:
            raise FoWIntegrityError(
                f"Probe {self.plan_key} (rng={self.rng_seed}) violated FoW: "
                f"cp_leak={self.cp_leak}, fow_violations={self.fow_violations}"
            )


@dataclasses.dataclass(frozen=True)
class FullRolloutResult:
    """Verified full-horizon confirmation outcome on a strictly disjoint RNG seed."""

    plan_key: str
    plan_id: int
    rng_seed: int
    horizon_turns: int
    outcome_score: float
    won: bool
    non_time_win: bool
    alive: bool
    capital_saved: bool
    bankrupt_turns: int
    end_turn: int
    victory_type: str = "NONE"
    cp_leak: int = 0
    fow_violations: int = 0
    wall_s: float = 0.0

    def assert_clean_fow(self) -> None:
        if int(self.cp_leak) != 0 or int(self.fow_violations) != 0:
            raise FoWIntegrityError(
                f"Full rollout {self.plan_key} (rng={self.rng_seed}) violated FoW: "
                f"cp_leak={self.cp_leak}, fow_violations={self.fow_violations}"
            )

    @classmethod
    def from_plan_rollout_outcome(
        cls,
        outcome: dw.PlanRolloutOutcome,
        *,
        plan_key: str,
        rng_seed: int,
        horizon_turns: int,
    ) -> "FullRolloutResult":
        return cls(
            plan_key=plan_key,
            plan_id=int(outcome.plan_id),
            rng_seed=int(rng_seed),
            horizon_turns=int(horizon_turns),
            outcome_score=float(dw.compute_plan_outcome_score(outcome)),
            won=bool(outcome.won),
            non_time_win=bool(outcome.non_time_win),
            alive=bool(outcome.alive),
            capital_saved=bool(outcome.capital_saved),
            bankrupt_turns=int(outcome.bankrupt_turns),
            end_turn=int(outcome.end_turn),
            victory_type=str(outcome.victory_type),
            cp_leak=int(outcome.cp_leak),
            fow_violations=int(outcome.fow_violations),
            wall_s=float(outcome.wall_s),
        )


def score_stage1_probe(
    v_end: float,
    cap_risk_end: float,
    delta_bankr: float,
    *,
    lambda_risk: float = 1.0,
    lambda_bkr: float = 0.05,
) -> float:
    """Exact Stage-1 composite probe score:
    `V_end - lambda_risk * cap_risk_end - lambda_bkr * max(0, delta_bankr)`.
    """
    return float(v_end) - float(lambda_risk) * float(cap_risk_end) - float(lambda_bkr) * max(0.0, float(delta_bankr))


@dataclasses.dataclass
class BeamCandidateSummary:
    """Stage-1 probe + optional Stage-2 confirmation summary for one candidate plan."""

    plan_key: str
    plan_id: int
    plan_name: str
    subsystems: Tuple[int, ...]
    plan_window: int
    stage1_rank: int
    stage1_v_end: float
    stage1_cap_risk_end: float
    stage1_survival_prob_20t: float
    stage1_delta_bankr: float
    stage1_composite_score: float
    selected_for_stage2: bool
    stage2_run: bool = False
    stage2_mean_score: Optional[float] = None
    stage2_mean_delta_vs_baseline: Optional[float] = None
    stage2_per_seed_deltas: List[float] = dataclasses.field(default_factory=list)
    stage2_confirm_wins: int = 0
    stage2_confirm_losses: int = 0
    confirmed_beats_baseline: bool = False
    repeatable_on_disjoint_rng: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_key": self.plan_key,
            "plan_id": self.plan_id,
            "plan_name": self.plan_name,
            "subsystems": list(self.subsystems),
            "plan_window": self.plan_window,
            "stage1_rank": self.stage1_rank,
            "stage1_v_end": round(self.stage1_v_end, 5),
            "stage1_cap_risk_end": round(self.stage1_cap_risk_end, 5),
            "stage1_survival_prob_20t": round(self.stage1_survival_prob_20t, 5),
            "stage1_delta_bankr": round(self.stage1_delta_bankr, 3),
            "stage1_composite_score": round(self.stage1_composite_score, 5),
            "selected_for_stage2": self.selected_for_stage2,
            "stage2_run": self.stage2_run,
            "stage2_mean_score": round(self.stage2_mean_score, 5) if self.stage2_mean_score is not None else None,
            "stage2_mean_delta_vs_baseline": (
                round(self.stage2_mean_delta_vs_baseline, 5)
                if self.stage2_mean_delta_vs_baseline is not None
                else None
            ),
            "stage2_per_seed_deltas": [round(x, 5) for x in self.stage2_per_seed_deltas],
            "stage2_confirm_wins": self.stage2_confirm_wins,
            "stage2_confirm_losses": self.stage2_confirm_losses,
            "confirmed_beats_baseline": self.confirmed_beats_baseline,
            "repeatable_on_disjoint_rng": self.repeatable_on_disjoint_rng,
        }


@dataclasses.dataclass
class BeamSearchResult:
    """Complete 2-stage value-guided beam search output + exact compute savings."""

    save_id: str
    fork_t: int
    n_candidates: int
    beam_width: int
    pruned_candidates: int
    baseline_stage1_v_end: float
    baseline_stage1_cap_risk_end: float
    baseline_stage1_bankrupt_turns: float
    baseline_stage2_mean_score: float
    best_beam: Optional[BeamCandidateSummary]
    any_confirmed_beat_baseline: bool
    any_repeatable_beat_baseline: bool
    stage1_probe_rollouts: int
    stage2_full_rollouts: int
    exhaustive_full_rollouts: int
    actual_sim_turns: int
    exhaustive_sim_turns: int
    full_rollouts_saved_pct: float
    rollouts_saved_pct: float
    compute_speedup_x: float
    rng_disjointness: Dict[str, Any]
    candidates: List[BeamCandidateSummary]
    wall_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "fork_t": self.fork_t,
            "n_candidates": self.n_candidates,
            "beam_width": self.beam_width,
            "pruned_candidates": self.pruned_candidates,
            "baseline_stage1_v_end": round(self.baseline_stage1_v_end, 5),
            "baseline_stage1_cap_risk_end": round(self.baseline_stage1_cap_risk_end, 5),
            "baseline_stage1_bankrupt_turns": round(self.baseline_stage1_bankrupt_turns, 3),
            "baseline_stage2_mean_score": round(self.baseline_stage2_mean_score, 5),
            "best_beam": self.best_beam.to_dict() if self.best_beam is not None else None,
            "any_confirmed_beat_baseline": self.any_confirmed_beat_baseline,
            "any_repeatable_beat_baseline": self.any_repeatable_beat_baseline,
            "stage1_probe_rollouts": self.stage1_probe_rollouts,
            "stage2_full_rollouts": self.stage2_full_rollouts,
            "exhaustive_full_rollouts": self.exhaustive_full_rollouts,
            "actual_sim_turns": self.actual_sim_turns,
            "exhaustive_sim_turns": self.exhaustive_sim_turns,
            "full_rollouts_saved_pct": round(self.full_rollouts_saved_pct, 2),
            "rollouts_saved_pct": round(self.rollouts_saved_pct, 2),
            "compute_speedup_x": round(self.compute_speedup_x, 2),
            "rng_disjointness": self.rng_disjointness,
            "wall_s": round(self.wall_s, 3),
            "candidates": [c.to_dict() for c in self.candidates],
        }


# Callable interfaces for real native BNW CPU workers or deterministic unit-test simulators
ProbeExecutor = Callable[
    [dw.StartingPosition, Optional[pilot32.NativePlanProposal], int, int],
    ProbeRolloutResult,
]
FullExecutor = Callable[
    [dw.StartingPosition, Optional[pilot32.NativePlanProposal], int, int],
    FullRolloutResult,
]


class ValueGuidedBeamSearch:
    """2-stage AlphaZero-style value-guided beam search cutting wasted CPU rollouts by 5x-8x.

    Stage 1: Run short probes (`probe_horizon_turns`, default 15T) for all candidate plans,
             score strictly from FoW Value + `cap_risk_20t` + solvency delta:
               `V_end - lambda_risk * cap_risk_end - lambda_bkr * max(0, delta_bankr)`
             and keep ONLY the top `beam_width` (default 4) beams.
    Stage 2: Expand ONLY those top-`beam_width` survivors to full horizon (`full_horizon_turns`,
             default 360T) across strictly disjoint `confirm_rng_seeds`, verifying repeatability
             against frozen baseline `Arm D` and tracking exact compute savings (`rollouts_saved_pct`).
    """

    def __init__(
        self,
        config: BeamSearchConfig = BeamSearchConfig(),
        *,
        plans: Optional[Sequence[pilot32.NativePlanProposal]] = None,
    ) -> None:
        self.config = config
        self.rng_audit = self.config.validate()
        self.plans: List[pilot32.NativePlanProposal] = (
            list(plans) if plans is not None else pilot32.build_32_plan_proposals()
        )
        if not self.plans:
            raise ValueError("ValueGuidedBeamSearch requires at least 1 candidate plan")

    def search(
        self,
        pos: dw.StartingPosition,
        *,
        probe_executor: ProbeExecutor,
        full_executor: FullExecutor,
    ) -> BeamSearchResult:
        """Execute 2-stage value-guided beam search on one critical turning-point position."""
        t0 = time.perf_counter()
        cfg = self.config
        n_plans = len(self.plans)
        eff_beam = min(int(cfg.beam_width), n_plans)

        # ------------------------------------------------------------------
        # Baseline Stage-1 probe (`plan=None` represents frozen Arm D control)
        # ------------------------------------------------------------------
        base_probes: List[ProbeRolloutResult] = []
        for rng_s in cfg.probe_rng_seeds:
            pr = probe_executor(pos, None, int(cfg.probe_horizon_turns), int(rng_s))
            pr.assert_clean_fow()
            base_probes.append(pr)
        base_v1 = float(np.mean([p.v_end for p in base_probes]))
        base_r1 = float(np.mean([p.cap_risk_end for p in base_probes]))
        base_bkr1 = float(np.mean([p.bankrupt_turns for p in base_probes]))

        # ------------------------------------------------------------------
        # Stage 1: Short 15-turn probe across all N candidates
        # ------------------------------------------------------------------
        staged: List[Tuple[float, pilot32.NativePlanProposal, float, float, float]] = []
        stage1_rollouts = 0
        for plan in self.plans:
            p_res: List[ProbeRolloutResult] = []
            for rng_s in cfg.probe_rng_seeds:
                pr = probe_executor(pos, plan, int(cfg.probe_horizon_turns), int(rng_s))
                pr.assert_clean_fow()
                p_res.append(pr)
                stage1_rollouts += 1
            v_mean = float(np.mean([p.v_end for p in p_res]))
            r_mean = float(np.mean([p.cap_risk_end for p in p_res]))
            bkr_mean = float(np.mean([p.bankrupt_turns for p in p_res]))
            d_bkr = bkr_mean - base_bkr1
            comp = score_stage1_probe(
                v_mean,
                r_mean,
                d_bkr,
                lambda_risk=cfg.lambda_risk,
                lambda_bkr=cfg.lambda_bkr,
            )
            staged.append((comp, plan, v_mean, r_mean, d_bkr))

        # Rank descending by Stage-1 composite score (deterministic tie-break on plan_id)
        staged.sort(key=lambda x: (-x[0], int(x[1].plan_id)))

        summaries: List[BeamCandidateSummary] = []
        plan_by_key: Dict[str, pilot32.NativePlanProposal] = {}
        for rank_idx, (comp, plan, v_mean, r_mean, d_bkr) in enumerate(staged, start=1):
            pkey = f"plan_{int(plan.plan_id):02d}"
            plan_by_key[pkey] = plan
            summaries.append(
                BeamCandidateSummary(
                    plan_key=pkey,
                    plan_id=int(plan.plan_id),
                    plan_name=str(plan.name),
                    subsystems=tuple(plan.subsystems),
                    plan_window=int(plan.plan_window),
                    stage1_rank=rank_idx,
                    stage1_v_end=v_mean,
                    stage1_cap_risk_end=r_mean,
                    stage1_survival_prob_20t=max(0.0, min(1.0, 1.0 - r_mean)),
                    stage1_delta_bankr=d_bkr,
                    stage1_composite_score=comp,
                    selected_for_stage2=(rank_idx <= eff_beam),
                )
            )

        # ------------------------------------------------------------------
        # Stage 2: Expand ONLY top `beam_width` beams to full horizon on disjoint RNGs
        # ------------------------------------------------------------------
        base_full_by_seed: Dict[int, FullRolloutResult] = {}
        for rng_s in cfg.confirm_rng_seeds:
            fr = full_executor(pos, None, int(cfg.full_horizon_turns), int(rng_s))
            fr.assert_clean_fow()
            base_full_by_seed[int(rng_s)] = fr
        base_full_mean = float(np.mean([r.outcome_score for r in base_full_by_seed.values()]))

        stage2_rollouts = 0
        for cand in summaries:
            if not cand.selected_for_stage2:
                continue
            plan = plan_by_key[cand.plan_key]
            scores_s: List[float] = []
            deltas_s: List[float] = []
            wins = 0
            losses = 0
            for rng_s in cfg.confirm_rng_seeds:
                fr = full_executor(pos, plan, int(cfg.full_horizon_turns), int(rng_s))
                fr.assert_clean_fow()
                stage2_rollouts += 1
                base_sc = base_full_by_seed[int(rng_s)].outcome_score
                delta = float(fr.outcome_score) - float(base_sc)
                scores_s.append(float(fr.outcome_score))
                deltas_s.append(delta)
                if delta >= float(cfg.min_confirm_margin):
                    wins += 1
                elif delta <= -float(cfg.min_confirm_margin):
                    losses += 1

            mean_sc = float(np.mean(scores_s))
            mean_delta = float(np.mean(deltas_s))
            cand.stage2_run = True
            cand.stage2_mean_score = mean_sc
            cand.stage2_mean_delta_vs_baseline = mean_delta
            cand.stage2_per_seed_deltas = deltas_s
            cand.stage2_confirm_wins = wins
            cand.stage2_confirm_losses = losses
            cand.confirmed_beats_baseline = bool(
                mean_delta >= float(cfg.min_confirm_margin) and wins > losses
            )
            # Repeatability check: beats baseline across ALL disjoint confirmation RNG seeds
            cand.repeatable_on_disjoint_rng = bool(
                wins == len(cfg.confirm_rng_seeds) and losses == 0
            )

        # Select best expanded beam by confirmed Stage-2 delta
        expanded = [c for c in summaries if c.stage2_run]
        best_beam = (
            max(
                expanded,
                key=lambda c: (
                    1 if c.repeatable_on_disjoint_rng else 0,
                    1 if c.confirmed_beats_baseline else 0,
                    c.stage2_mean_delta_vs_baseline if c.stage2_mean_delta_vs_baseline is not None else -1e9,
                    c.stage1_composite_score,
                ),
            )
            if expanded
            else None
        )

        # Exact compute savings vs exhaustive N-plan full-horizon search
        n_conf_seeds = len(cfg.confirm_rng_seeds)
        exhaustive_full_rollouts = n_plans * n_conf_seeds
        exhaustive_sim_turns = exhaustive_full_rollouts * int(cfg.full_horizon_turns)
        actual_sim_turns = (
            stage1_rollouts * int(cfg.probe_horizon_turns)
            + stage2_rollouts * int(cfg.full_horizon_turns)
        )
        full_rollouts_saved_pct = 100.0 * (
            1.0 - float(stage2_rollouts) / float(max(1, exhaustive_full_rollouts))
        )
        rollouts_saved_pct = 100.0 * (
            1.0 - float(actual_sim_turns) / float(max(1, exhaustive_sim_turns))
        )
        speedup_x = float(exhaustive_sim_turns) / float(max(1, actual_sim_turns))

        return BeamSearchResult(
            save_id=pos.save_id,
            fork_t=int(pos.fork_t),
            n_candidates=n_plans,
            beam_width=eff_beam,
            pruned_candidates=n_plans - eff_beam,
            baseline_stage1_v_end=base_v1,
            baseline_stage1_cap_risk_end=base_r1,
            baseline_stage1_bankrupt_turns=base_bkr1,
            baseline_stage2_mean_score=base_full_mean,
            best_beam=best_beam,
            any_confirmed_beat_baseline=any(c.confirmed_beats_baseline for c in expanded),
            any_repeatable_beat_baseline=any(c.repeatable_on_disjoint_rng for c in expanded),
            stage1_probe_rollouts=stage1_rollouts,
            stage2_full_rollouts=stage2_rollouts,
            exhaustive_full_rollouts=exhaustive_full_rollouts,
            actual_sim_turns=actual_sim_turns,
            exhaustive_sim_turns=exhaustive_sim_turns,
            full_rollouts_saved_pct=full_rollouts_saved_pct,
            rollouts_saved_pct=rollouts_saved_pct,
            compute_speedup_x=speedup_x,
            rng_disjointness=dict(self.rng_audit),
            candidates=summaries,
            wall_s=time.perf_counter() - t0,
        )


def make_model_scored_probe_executor(
    native_executor: pilot32.NativeRolloutExecutor,
    model: Any,
    *,
    base_checkpoint: str = pilot32.DEFAULT_ARM_D_CHECKPOINT,
    device: Optional[str] = None,
) -> ProbeExecutor:
    """Wrap a native BNW CPU rollout executor + `PureCivFormer` into a Stage-1 FoW probe executor.

    Runs the real 15-turn rollout via `native_executor`, extracts the terminal Seat-0 FoW world
    frame from its recorded `.fct1`, and scores `(v_end, cap_risk_end)` with `model`.
    """

    def _exec(
        pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon_turns: int,
        rng_seed: int,
    ) -> ProbeRolloutResult:
        if plan is None:
            arms = pilot32.build_4way_defense_benchmark_arms(
                pos, rng_seed=rng_seed, base_checkpoint=base_checkpoint
            )
            env = arms["ordinary"].to_runtime_env()
            pkey = "ordinary"
            pid = -1
        else:
            env = plan.to_runtime_env(pos, base_checkpoint=base_checkpoint, rng_seed=rng_seed)
            pkey = f"plan_{int(plan.plan_id):02d}"
            pid = int(plan.plan_id)

        out = native_executor(pos, pkey, env, int(horizon_turns), int(rng_seed), "stage1_probe")
        if out.fct1_path and Path(out.fct1_path).is_file():
            tl = extract_seat0_world_timeline_from_fct1(out.fct1_path, seat=0)
            if tl["turn"].size > 0:
                last_frame = {k: v[-1:] for k, v in tl.items() if k != "turn"}
                v_arr, r_arr = score_world_frames_with_model(model, last_frame, device=device)
                v_end = float(v_arr[0])
                r_end = float(r_arr[0])
            else:
                v_end = float(dw.compute_plan_outcome_score(out))
                r_end = 0.0 if out.capital_saved else 1.0
        else:
            v_end = float(dw.compute_plan_outcome_score(out))
            r_end = 0.0 if out.capital_saved else 1.0

        return ProbeRolloutResult(
            plan_key=pkey,
            plan_id=pid,
            rng_seed=int(rng_seed),
            horizon_turns=int(horizon_turns),
            v_end=v_end,
            cap_risk_end=r_end,
            bankrupt_turns=int(out.bankrupt_turns),
            cp_leak=int(out.cp_leak),
            fow_violations=int(out.fow_violations),
            end_turn=int(out.end_turn),
            fct1_path=out.fct1_path,
            wall_s=float(out.wall_s),
        )

    return _exec


def make_native_full_executor(
    native_executor: pilot32.NativeRolloutExecutor,
    *,
    base_checkpoint: str = pilot32.DEFAULT_ARM_D_CHECKPOINT,
) -> FullExecutor:
    """Wrap a native BNW CPU rollout executor into a Stage-2 full-horizon confirmation executor."""

    def _exec(
        pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon_turns: int,
        rng_seed: int,
    ) -> FullRolloutResult:
        if plan is None:
            arms = pilot32.build_4way_defense_benchmark_arms(
                pos, rng_seed=rng_seed, base_checkpoint=base_checkpoint
            )
            env = arms["ordinary"].to_runtime_env()
            pkey = "ordinary"
        else:
            env = plan.to_runtime_env(pos, base_checkpoint=base_checkpoint, rng_seed=rng_seed)
            pkey = f"plan_{int(plan.plan_id):02d}"

        out = native_executor(pos, pkey, env, int(horizon_turns), int(rng_seed), "stage2_confirm")
        return FullRolloutResult.from_plan_rollout_outcome(
            out, plan_key=pkey, rng_seed=int(rng_seed), horizon_turns=int(horizon_turns)
        )

    return _exec


# ============================================================================
# 4. Deterministic Local Dry-Run Executors (Zero-VM Smoke Verification)
# ============================================================================

def _make_dry_run_executors() -> Tuple[ProbeExecutor, FullExecutor]:
    """Deterministic zero-VM executors for `--dry-run` validation on controller."""

    def _plan_signal(pos: dw.StartingPosition, plan: Optional[pilot32.NativePlanProposal]) -> Tuple[float, float, int]:
        if plan is None:
            return (-0.20, 0.55, 6)
        # Defense/hybrid plans shine on threatened saves; science plans shine on peaceful saves
        regime = str(pos.metadata.get("regime", pos.bucket)).lower()
        if "threat" in regime:
            bonus = 0.55 if plan.category in ("coord_defense", "diplomacy_coord") else 0.10
            risk = 0.12 if plan.category in ("coord_defense", "diplomacy_coord") else 0.50
            bkr = 4 if plan.category == "coord_defense" else 7
        else:
            bonus = 0.45 if plan.category in ("macro_science", "hybrid_macro_def") else 0.05
            risk = 0.08 if plan.category in ("macro_science", "hybrid_macro_def") else 0.20
            bkr = 2 if plan.category == "macro_science" else 8
        det_jit = ((plan.plan_id * 37 + pos.seed) % 11) * 0.015
        return (-0.20 + bonus + det_jit, max(0.02, risk - det_jit * 0.5), bkr)

    def _probe(
        pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon: int,
        rng_seed: int,
    ) -> ProbeRolloutResult:
        v_end, r_end, bkr = _plan_signal(pos, plan)
        noise = (((rng_seed * 13 + (0 if plan is None else plan.plan_id)) % 7) - 3) * 0.01
        return ProbeRolloutResult(
            plan_key="ordinary" if plan is None else f"plan_{plan.plan_id:02d}",
            plan_id=-1 if plan is None else int(plan.plan_id),
            rng_seed=int(rng_seed),
            horizon_turns=int(horizon),
            v_end=v_end + noise,
            cap_risk_end=max(0.0, min(1.0, r_end - noise * 0.5)),
            bankrupt_turns=bkr,
            end_turn=int(pos.fork_t) + int(horizon),
        )

    def _full(
        pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon: int,
        rng_seed: int,
    ) -> FullRolloutResult:
        v_end, r_end, bkr = _plan_signal(pos, plan)
        noise = (((rng_seed * 17 + (0 if plan is None else plan.plan_id)) % 7) - 3) * 0.02
        sc = 1.5 * v_end - 1.2 * r_end - 0.02 * bkr + noise
        won = sc > 0.25
        return FullRolloutResult(
            plan_key="ordinary" if plan is None else f"plan_{plan.plan_id:02d}",
            plan_id=-1 if plan is None else int(plan.plan_id),
            rng_seed=int(rng_seed),
            horizon_turns=int(horizon),
            outcome_score=sc,
            won=won,
            non_time_win=won,
            alive=(r_end < 0.45),
            capital_saved=(r_end < 0.45),
            bankrupt_turns=bkr,
            end_turn=min(360, int(pos.fork_t) + int(horizon)),
            victory_type="SCIENCE" if won else "NONE",
        )

    return _probe, _full


# ============================================================================
# 5. CLI Entrypoint (`turning-points` & `beam-search`)
# ============================================================================

def _cmd_turning_points(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if in_path.suffix.lower() == ".json":
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        traj = raw["trajectory"]
        v_preds = raw["value_preds"]
        r_preds = raw.get("cap_risk_preds")
    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint (.cvfc/.pt) is required when scoring .fct1/.npz trajectories")
        import torch
        from civ_ai.civ5.models.pure_civformer import load_cvfc_binary

        dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt = Path(args.checkpoint)
        if ckpt.suffix.lower() == ".pt":
            payload = torch.load(ckpt, map_location=dev, weights_only=False)
            model = payload["model"] if isinstance(payload, Mapping) and "model" in payload else payload
        else:
            model = load_cvfc_binary(ckpt, device=dev)

        if in_path.suffix.lower() == ".npz":
            with np.load(in_path, allow_pickle=False) as z:
                frames = {k: z[k] for k in z.files}
            traj = frames["turn"].astype(np.int64)
        else:
            frames = extract_seat0_world_timeline_from_fct1(in_path, seat=int(args.seat))
            traj = frames["turn"]
        v_preds, r_preds = score_world_frames_with_model(model, frames, device=dev)

    tps = find_critical_turning_points(
        traj,
        v_preds,
        r_preds,
        top_k=int(args.top_k),
        window=int(args.window),
        min_gap_turns=int(args.min_gap_turns),
        lead_offset_turns=int(args.lead_offset_turns),
        min_turn=int(args.min_turn),
    )
    rep = {
        "input": str(in_path),
        "top_k": int(args.top_k),
        "window": int(args.window),
        "min_gap_turns": int(args.min_gap_turns),
        "turning_points": [tp.to_dict() for tp in tps],
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return 0


def _cmd_beam_search(args: argparse.Namespace) -> int:
    probe_seeds = tuple(int(x) for x in args.probe_rng_seeds.split(",") if x.strip())
    confirm_seeds = tuple(int(x) for x in args.confirm_rng_seeds.split(",") if x.strip())
    cfg = BeamSearchConfig(
        probe_horizon_turns=int(args.probe_horizon),
        full_horizon_turns=int(args.full_horizon),
        beam_width=int(args.beam_width),
        probe_rng_seeds=probe_seeds,
        confirm_rng_seeds=confirm_seeds,
        lambda_risk=float(args.lambda_risk),
        lambda_bkr=float(args.lambda_bkr),
        min_confirm_margin=float(args.min_confirm_margin),
    )
    searcher = ValueGuidedBeamSearch(cfg)
    positions = pilot32.build_64_position_pool(
        n_positions=max(3, int(args.n_positions)),
        allow_small_pool=True,
    )[: int(args.n_positions)]

    if not args.dry_run:
        raise RuntimeError(
            "Live CPU VM beam-search requires wiring a NativeRolloutExecutor via "
            "make_model_scored_probe_executor / make_native_full_executor; pass --dry-run for local smoke."
        )

    probe_ex, full_ex = _make_dry_run_executors()
    results = [searcher.search(p, probe_executor=probe_ex, full_executor=full_ex) for p in positions]
    mean_saved = float(np.mean([r.rollouts_saved_pct for r in results])) if results else 0.0
    mean_speedup = float(np.mean([r.compute_speedup_x for r in results])) if results else 1.0
    rep = {
        "dry_run": True,
        "config": dataclasses.asdict(cfg),
        "n_positions": len(results),
        "confirmed_beat_positions": sum(1 for r in results if r.any_confirmed_beat_baseline),
        "repeatable_beat_positions": sum(1 for r in results if r.any_repeatable_beat_baseline),
        "mean_rollouts_saved_pct": round(mean_saved, 2),
        "mean_compute_speedup_x": round(mean_speedup, 2),
        "results": [r.to_dict() for r in results],
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=2), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="AlphaZero-Style Critical Turning-Point Detector & Value-Guided Beam Search"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("turning-points", help="Identify top-K critical turning points in a game trajectory")
    tp.add_argument("--input", required=True, help="Path to .fct1(.gz), .npz, or pre-scored trajectory .json")
    tp.add_argument("--checkpoint", default="", help="Model .cvfc or .pt checkpoint (required for .fct1/.npz)")
    tp.add_argument("--seat", type=int, default=0)
    tp.add_argument("--top-k", type=int, default=3)
    tp.add_argument("--window", type=int, default=10)
    tp.add_argument("--min-gap-turns", type=int, default=15)
    tp.add_argument("--lead-offset-turns", type=int, default=10)
    tp.add_argument("--min-turn", type=int, default=15)
    tp.add_argument("--device", default="")
    tp.add_argument("--out-json", default="")

    bs = sub.add_parser("beam-search", help="Run 2-stage value-guided beam search (15T probe -> top-4 full)")
    bs.add_argument("--n-positions", type=int, default=3)
    bs.add_argument("--probe-horizon", type=int, default=15)
    bs.add_argument("--full-horizon", type=int, default=360)
    bs.add_argument("--beam-width", type=int, default=4)
    bs.add_argument("--probe-rng-seeds", default="101")
    bs.add_argument("--confirm-rng-seeds", default="201,202")
    bs.add_argument("--lambda-risk", type=float, default=1.0)
    bs.add_argument("--lambda-bkr", type=float, default=0.05)
    bs.add_argument("--min-confirm-margin", type=float, default=0.05)
    bs.add_argument("--dry-run", action="store_true")
    bs.add_argument("--out-json", default="")

    args = ap.parse_args(argv)
    if args.cmd == "turning-points":
        return _cmd_turning_points(args)
    return _cmd_beam_search(args)


if __name__ == "__main__":
    raise SystemExit(main())
