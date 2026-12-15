"""Zero-PyTorch Pure-NumPy inference for `PureCivFormerValueCritic` (`critic_real.pt` -> `.npz`).

Enables strictly FoW-legal Neural Critic-Guided Receding Search (`--score-mode critic_v1`)
on bare Spot CPU worker VMs without requiring PyTorch or GPUs.

Reads ONLY Seat-0's FoW-certified world snapshot (`CppWorldFrame` from a segment `.fct1`),
matching `PureCivFormerValueCritic.forward_all(...)` in `scripts/fc_train_value_critic.py`
to FP32 numerical parity (`< 1e-5` max abs diff across `L in {64, 96, 128, 192}`).
"""
from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

# Exact C++ FCT1 binary constants (matching cpp/policy/CivFullControlNet.h & fc_online_actor_worker.py)
_FCT1_MAGIC: int = 0x31544346
_FCT1_VERSION: int = 1
_FCT1_DTYPE_FP16: int = 1
_FCT1_FLAG_VARLEN_WORLD: int = 1 << 0
_FCT1_FRAME_WORLD: int = 1
_FCT1_FRAME_DECISION: int = 2
_FCT1_FRAME_OUTCOME: int = 3
_VALID_WORLD_BUCKETS = (64, 96, 128, 192)
_D_WORLD_IN_SUPPORTED = (24, 32)
_D_ACT_IN: int = 16
_D_CAND_IN: int = 16
_D_MEM: int = 64
_N_PLANS: int = 10
_L_WORLD_DEFAULT: int = 64
_HDR = struct.Struct("<6I")
_FTYPE = struct.Struct("<I")
_WMETA = struct.Struct("<Iii2h4B")
_DMETA = struct.Struct("<2i4BI4h2f")
_OUTCOME = struct.Struct("<2i4Bf")

RMS_EPS: float = 1e-5
LAYER_NORM_EPS: float = 1e-5
WORLD_SLOT_EMP: int = 0
WORLD_SLOT_MEM: int = 1
WORLD_SLOT_PLAN: int = 2
N_DIST_BUCKETS: int = 11
N_DIR_BUCKETS: int = 7
N_REL_BUCKETS: int = 4
NON_SPATIAL_DIST: int = 10
SAME_OR_NON_SPATIAL_DIR: int = 6
NON_SPATIAL_REL_SENTINEL: int = 900
NUM_WORLD_TYPES: int = 16

_WORLD_SIDE_REL_LUT = np.array(
    [
        [0, 1, 2, 3],
        [1, 2, 3, 3],
        [2, 3, 2, 3],
        [3, 3, 3, 3],
    ],
    dtype=np.int64,
)

# Keys needed strictly for PureCivFormer.encode_world + PureCivFormerValueCritic MLP heads
_REQUIRED_PREFIXES = (
    "encoder.world_in_fc1.",
    "encoder.world_in_fc2.",
    "encoder.world_type_emb.",
    "encoder.world_in_norm.",
    "encoder.mem_to_tok.",
    "encoder.plan_fc1.",
    "encoder.plan_fc2.",
    "encoder.plan_basis",
    "encoder.world_blocks.",
    "encoder.world_final_norm.",
    "encoder.world_pma.",
    "encoder.mem_gru.",
    "in_norm.",
    "fc1.",
    "norm1.",
    "fc2.",
    "norm2.",
    "win_head.",
    "cap_risk_head.",
    "cap_risk_50t_head.",
)


def _silu(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    return x_f / (1.0 + np.exp(-np.clip(x_f, -80.0, 80.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x_f, -80.0, 80.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    m = np.max(x_f, axis=axis, keepdims=True)
    e = np.exp(x_f - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f * x_f, axis=-1, keepdims=True) + np.float32(eps))
    return (x_f * inv_rms) * weight


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = LAYER_NORM_EPS) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    mean = np.mean(x_f, axis=-1, keepdims=True)
    var = np.mean((x_f - mean) ** 2, axis=-1, keepdims=True)
    return ((x_f - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


def _linear(x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> np.ndarray:
    y = np.matmul(x, weight.T)
    if bias is not None:
        y = y + bias
    return y


def _gru_cell(
    x: np.ndarray,
    h: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> np.ndarray:
    """Exact NumPy equivalent of `torch.nn.GRUCell` (PyTorch reset/update/new gate order)."""
    gi = np.matmul(x, w_ih.T) + b_ih
    gh = np.matmul(h, w_hh.T) + b_hh
    i_r, i_z, i_n = np.split(gi, 3, axis=-1)
    h_r, h_z, h_n = np.split(gh, 3, axis=-1)
    r = _sigmoid(i_r + h_r)
    z = _sigmoid(i_z + h_z)
    n = np.tanh(i_n + r * h_n)
    return (np.float32(1.0) - z) * n + z * h


def compute_hex_bias_indices_np(
    qr_i: np.ndarray,
    qr_j: np.ndarray,
    map_w: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact NumPy replica of `pure_civformer.compute_hex_bias_indices`."""
    qi = np.asarray(qr_i[..., 0], dtype=np.int64)[..., :, None]
    ri = np.asarray(qr_i[..., 1], dtype=np.int64)[..., :, None]
    qj = np.asarray(qr_j[..., 0], dtype=np.int64)[..., None, :]
    rj = np.asarray(qr_j[..., 1], dtype=np.int64)[..., None, :]

    valid = (
        (ri >= 0)
        & (rj >= 0)
        & (np.abs(qi) < NON_SPATIAL_REL_SENTINEL)
        & (np.abs(qj) < NON_SPATIAL_REL_SENTINEL)
    )
    dq = qj - qi
    dr = rj - ri

    if int(map_w) > 0:
        w = int(map_w)
        # Match torch.round (round-half-to-even, same as np.rint)
        k_base = np.rint((dq.astype(np.float32) + 0.5 * dr.astype(np.float32)) / float(w)).astype(np.int64)
        dq0 = dq - k_base * w
        dq_m = dq0 - w
        dq_p = dq0 + w

        d0 = np.maximum(np.maximum(np.abs(dq0), np.abs(dr)), np.abs(dq0 + dr))
        dm = np.maximum(np.maximum(np.abs(dq_m), np.abs(dr)), np.abs(dq_m + dr))
        dp = np.maximum(np.maximum(np.abs(dq_p), np.abs(dr)), np.abs(dq_p + dr))

        best_dq = np.where(dm < d0, dq_m, dq0)
        best_d = np.minimum(dm, d0)
        best_dq = np.where(dp < best_d, dq_p, best_dq)
        dq = best_dq

    ds = -dq - dr
    d_hex = np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(ds))

    b_dist = np.full(d_hex.shape, 9, dtype=np.int64)
    b_dist = np.where((d_hex >= 12) & (d_hex <= 17), 8, b_dist)
    b_dist = np.where((d_hex >= 8) & (d_hex <= 11), 7, b_dist)
    b_dist = np.where((d_hex >= 6) & (d_hex <= 7), 6, b_dist)
    b_dist = np.where(d_hex <= 5, np.clip(d_hex, 0, 5), b_dist)
    b_dist = np.where(valid, b_dist, NON_SPATIAL_DIST)

    s0 = (dq > 0) & (dr <= 0) & (ds < 0)
    s1 = (dq > 0) & (dr < 0) & (ds >= 0)
    s2 = (dq <= 0) & (dr < 0) & (ds > 0)
    s3 = (dq < 0) & (dr >= 0) & (ds > 0)
    s4 = (dq < 0) & (dr > 0) & (ds <= 0)
    s5 = (dq >= 0) & (dr > 0) & (ds < 0)

    b_dir = np.full(d_hex.shape, SAME_OR_NON_SPATIAL_DIR, dtype=np.int64)
    b_dir = np.where(s0, 0, b_dir)
    b_dir = np.where(s1, 1, b_dir)
    b_dir = np.where(s2, 2, b_dir)
    b_dir = np.where(s3, 3, b_dir)
    b_dir = np.where(s4, 4, b_dir)
    b_dir = np.where(s5, 5, b_dir)
    b_dir = np.where(valid & (d_hex > 0), b_dir, SAME_OR_NON_SPATIAL_DIR)
    return b_dist, b_dir


def _masked_softmax_np(scores: np.ndarray, key_mask: np.ndarray) -> np.ndarray:
    any_valid = np.any(key_mask, axis=-1, keepdims=True)
    safe_mask = np.where(any_valid, key_mask, True)
    masked = np.where(safe_mask, scores, np.float32(-1e9))
    probs = _softmax(masked, axis=-1)
    return np.where(any_valid, probs, np.float32(0.0))


def export_critic_pt_to_npz(pt_path: Path | str, out_npz: Path | str) -> Dict[str, Any]:
    """Convert a trained `PureCivFormerValueCritic` `.pt` checkpoint to a compact pure-NumPy `.npz`.

    Requires PyTorch ONLY during this one-time offline export on the controller.
    """
    import torch  # local import so CPU workers never require PyTorch

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    arrays: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if any(k.startswith(pref) for pref in _REQUIRED_PREFIXES):
            arrays[k] = v.detach().cpu().float().numpy()

    n_blocks = 0
    while f"encoder.world_blocks.{n_blocks}.qkv.weight" in arrays:
        n_blocks += 1
    if n_blocks == 0:
        raise ValueError(f"No encoder.world_blocks found in {pt_path}")

    d_model = int(arrays["encoder.world_in_fc2.weight"].shape[0])
    d_mem = int(arrays["encoder.mem_to_tok.weight"].shape[1])
    n_heads = int(arrays["encoder.world_blocks.0.hex_bias_geom"].shape[0])
    has_cap50 = "cap_risk_50t_head.weight" in arrays

    arrays["__meta_n_blocks"] = np.array([n_blocks], dtype=np.int32)
    arrays["__meta_d_model"] = np.array([d_model], dtype=np.int32)
    arrays["__meta_d_mem"] = np.array([d_mem], dtype=np.int32)
    arrays["__meta_n_heads"] = np.array([n_heads], dtype=np.int32)
    arrays["__meta_has_cap50"] = np.array([1 if has_cap50 else 0], dtype=np.int32)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **arrays)
    return {
        "out_npz": str(out_path),
        "n_tensors": len(arrays) - 5,
        "n_blocks": n_blocks,
        "d_model": d_model,
        "d_mem": d_mem,
        "n_heads": n_heads,
        "has_cap50": has_cap50,
        "size_bytes": out_path.stat().st_size,
    }


class NumPyValueCritic:
    """Zero-PyTorch pure-NumPy evaluator matching `PureCivFormerValueCritic.forward_all`."""

    def __init__(self, weights: Mapping[str, np.ndarray]) -> None:
        self.w: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in weights.items()}
        self.n_blocks = int(self.w["__meta_n_blocks"][0])
        self.d_model = int(self.w["__meta_d_model"][0])
        self.d_mem = int(self.w["__meta_d_mem"][0])
        self.n_heads = int(self.w["__meta_n_heads"][0])
        self.d_head = self.d_model // self.n_heads
        self.scale = np.float32(1.0 / math.sqrt(float(self.d_head)))
        self.has_cap50 = bool(int(self.w["__meta_has_cap50"][0]) != 0)
        self.d_world_in = int(self.w["encoder.world_in_fc1.weight"].shape[1])

    @classmethod
    def from_npz(cls, npz_path: Path | str) -> "NumPyValueCritic":
        with np.load(str(npz_path), allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    def encode_world(
        self,
        world_feat: np.ndarray,
        world_type: np.ndarray,
        world_mask: np.ndarray,
        world_hex_qr: np.ndarray,
        world_rel: np.ndarray,
        mem_prev: Optional[np.ndarray] = None,
        map_w: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run PureCivFormer world encoder on `[B, L, D_in]` arrays (float32)."""
        wf = np.asarray(world_feat, dtype=np.float32)
        if wf.shape[-1] > self.d_world_in:
            wf = wf[..., : self.d_world_in]
        elif wf.shape[-1] < self.d_world_in:
            pad = np.zeros((*wf.shape[:-1], self.d_world_in - wf.shape[-1]), dtype=np.float32)
            wf = np.concatenate([wf, pad], axis=-1)
        B, L, _ = wf.shape
        wm = np.asarray(world_mask, dtype=bool).reshape(B, L)
        wt = np.clip(np.asarray(world_type, dtype=np.int64).reshape(B, L), 0, NUM_WORLD_TYPES - 1)
        qr = np.asarray(world_hex_qr, dtype=np.int64).reshape(B, L, 2)
        wrel = np.clip(np.asarray(world_rel, dtype=np.int64).reshape(B, L, L), 0, N_REL_BUCKETS - 1)
        mem = (
            np.zeros((B, self.d_mem), dtype=np.float32)
            if mem_prev is None
            else np.asarray(mem_prev, dtype=np.float32).reshape(B, self.d_mem)
        )

        w = self.w
        tok = _linear(
            _silu(_linear(wf, w["encoder.world_in_fc1.weight"], w["encoder.world_in_fc1.bias"])),
            w["encoder.world_in_fc2.weight"],
            w["encoder.world_in_fc2.bias"],
        )
        h_emp_raw = tok[:, WORLD_SLOT_EMP, :]
        h_mem_tok = _linear(mem, w["encoder.mem_to_tok.weight"], w["encoder.mem_to_tok.bias"])
        plan_in = np.concatenate([h_emp_raw, mem], axis=-1)
        plan_logits = _linear(
            _silu(_linear(plan_in, w["encoder.plan_fc1.weight"], w["encoder.plan_fc1.bias"])),
            w["encoder.plan_fc2.weight"],
            w["encoder.plan_fc2.bias"],
        )
        plan_probs = _softmax(plan_logits, axis=-1)
        h_plan_tok = np.matmul(plan_probs, w["encoder.plan_basis"])

        if L > WORLD_SLOT_PLAN:
            tok = tok.copy()
            tok[:, WORLD_SLOT_MEM, :] = h_mem_tok
            tok[:, WORLD_SLOT_PLAN, :] = h_plan_tok
        elif L > WORLD_SLOT_MEM:
            tok = tok.copy()
            tok[:, WORLD_SLOT_MEM, :] = h_mem_tok

        tok = _rms_norm(tok + w["encoder.world_type_emb.weight"][wt], w["encoder.world_in_norm.weight"])
        wm_f = wm.astype(np.float32)[:, :, None]
        x = tok * wm_f

        b_dist, b_dir = compute_hex_bias_indices_np(qr, qr, map_w=int(map_w))
        flat_geom_idx = np.clip(b_dist * N_DIR_BUCKETS + b_dir, 0, N_DIST_BUCKETS * N_DIR_BUCKETS - 1)
        key_mask = wm[:, None, None, :]

        H, Dh, D = self.n_heads, self.d_head, self.d_model
        for bi in range(self.n_blocks):
            p = f"encoder.world_blocks.{bi}."
            h = _rms_norm(x, w[p + "norm1.weight"])
            qkv = _linear(h, w[p + "qkv.weight"]).reshape(B, L, 3, H, Dh)
            q = np.transpose(qkv[:, :, 0], (0, 2, 1, 3))  # [B, H, L, Dh]
            k = np.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = np.transpose(qkv[:, :, 2], (0, 2, 1, 3))

            geom_flat = w[p + "hex_bias_geom"].reshape(H, N_DIST_BUCKETS * N_DIR_BUCKETS)
            geom_bias = np.transpose(geom_flat[:, flat_geom_idx], (1, 0, 2, 3))
            rel_bias = np.transpose(w[p + "hex_bias_rel"][:, wrel], (1, 0, 2, 3))

            scores = np.matmul(q, np.transpose(k, (0, 1, 3, 2))) * self.scale + geom_bias + rel_bias
            attn = _masked_softmax_np(scores, key_mask)
            ctx = np.transpose(np.matmul(attn, v), (0, 2, 1, 3)).reshape(B, L, D)
            x = x + _linear(ctx, w[p + "out_proj.weight"])

            h2 = _rms_norm(x, w[p + "norm2.weight"])
            ffn_out = _linear(
                _silu(_linear(h2, w[p + "ffn.w_gate.weight"])) * _linear(h2, w[p + "ffn.w_up.weight"]),
                w[p + "ffn.w_down.weight"],
            )
            x = (x + ffn_out) * wm_f

        H_world = _rms_norm(x, w["encoder.world_final_norm.weight"]) * wm_f

        # PMA_4 pooling
        seeds = w["encoder.world_pma.seeds"]
        S = int(seeds.shape[0])
        q_in_1 = _rms_norm(seeds, w["encoder.world_pma.norm_q.weight"])
        q_in = np.broadcast_to(q_in_1[None, :, :], (B, S, D))
        kv_in = _rms_norm(H_world, w["encoder.world_pma.norm_kv.weight"])
        pq = np.transpose(_linear(q_in, w["encoder.world_pma.q_proj.weight"]).reshape(B, S, H, Dh), (0, 2, 1, 3))
        pkv = _linear(kv_in, w["encoder.world_pma.kv_proj.weight"]).reshape(B, L, 2, H, Dh)
        pk = np.transpose(pkv[:, :, 0], (0, 2, 1, 3))
        pv = np.transpose(pkv[:, :, 1], (0, 2, 1, 3))
        p_attn = _masked_softmax_np(np.matmul(pq, np.transpose(pk, (0, 1, 3, 2))) * self.scale, key_mask)
        p_out = np.transpose(np.matmul(p_attn, pv), (0, 2, 1, 3)).reshape(B, S, D)
        p_out = _linear(p_out, w["encoder.world_pma.out_proj.weight"]) + q_in
        pma_summary = _linear(
            p_out.reshape(B, S * D),
            w["encoder.world_pma.summary_proj.weight"],
            w["encoder.world_pma.summary_proj.bias"],
        )

        gru_in = np.concatenate([H_world[:, WORLD_SLOT_EMP, :], pma_summary], axis=-1)
        mem_next = _gru_cell(
            gru_in,
            mem,
            w["encoder.mem_gru.weight_ih"],
            w["encoder.mem_gru.weight_hh"],
            w["encoder.mem_gru.bias_ih"],
            w["encoder.mem_gru.bias_hh"],
        )
        return H_world, pma_summary, mem_next, plan_probs

    def predict_batch(
        self,
        world_feat: np.ndarray,
        world_type: np.ndarray,
        world_mask: np.ndarray,
        world_hex_qr: np.ndarray,
        world_rel: np.ndarray,
        mem_prev: Optional[np.ndarray],
        turn: np.ndarray,
        diff_id: np.ndarray,
        map_w: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Exact NumPy equivalent of `PureCivFormerValueCritic.forward_all(...)` in eval mode."""
        H_world, pma_summary, mem_next, plan_probs = self.encode_world(
            world_feat,
            world_type,
            world_mask,
            world_hex_qr,
            world_rel,
            mem_prev=mem_prev,
            map_w=map_w,
        )
        h_emp = H_world[:, WORLD_SLOT_EMP, :]
        turn_f = (np.asarray(turn, dtype=np.float32).reshape(-1, 1)) / np.float32(330.0)
        diff_f = (np.asarray(diff_id, dtype=np.float32).reshape(-1, 1)) / np.float32(7.0)
        feat = np.concatenate([h_emp, pma_summary, mem_next, plan_probs, turn_f, diff_f], axis=-1)
        w = self.w
        h = _layer_norm(feat, w["in_norm.weight"], w["in_norm.bias"])
        h = _silu(_layer_norm(_linear(h, w["fc1.weight"], w["fc1.bias"]), w["norm1.weight"], w["norm1.bias"]))
        h = h + _silu(_layer_norm(_linear(h, w["fc2.weight"], w["fc2.bias"]), w["norm2.weight"], w["norm2.bias"]))
        win_logit = _linear(h, w["win_head.weight"], w["win_head.bias"]).reshape(-1)
        cap20_logit = _linear(h, w["cap_risk_head.weight"], w["cap_risk_head.bias"]).reshape(-1)
        cap50_logit = (
            _linear(h, w["cap_risk_50t_head.weight"], w["cap_risk_50t_head.bias"]).reshape(-1)
            if self.has_cap50
            else None
        )
        return win_logit, cap20_logit, cap50_logit

    def score_world_frame(self, world_frame: Any, *, diff_id: int) -> Dict[str, float]:
        """Score a single `CppWorldFrame` or parsed dict from a Seat-0 FoW `.fct1` trace."""
        if isinstance(world_frame, Mapping):
            wf = np.asarray(world_frame["world_feat"], dtype=np.float32)[None, :, :]
            wt = np.asarray(world_frame["world_type"], dtype=np.int64)[None, :]
            wm = np.asarray(world_frame["world_mask"], dtype=bool)[None, :]
            qr = np.asarray(world_frame["world_hex_qr"], dtype=np.int64)[None, :, :]
            wrel = np.asarray(world_frame["world_rel"], dtype=np.int64)[None, :, :]
            mem_raw = world_frame.get("mem_prev", world_frame.get("mem"))
            mem_prev = (
                np.asarray(mem_raw, dtype=np.float32)[None, :]
                if mem_raw is not None
                else np.zeros((1, self.d_mem), dtype=np.float32)
            )
            turn_i = int(world_frame["turn"])
            map_w = int(world_frame.get("map_w", 0) or 0)
        else:
            wf = np.asarray(world_frame.feat, dtype=np.float32)[None, :, :]
            wt = np.asarray(world_frame.type_id, dtype=np.int64)[None, :]
            wm = np.asarray(world_frame.mask, dtype=bool)[None, :]
            qr = np.asarray(world_frame.hex_qr, dtype=np.int64)[None, :, :]
            wrel = np.asarray(world_frame.get_rel_id(), dtype=np.int64)[None, :, :]
            mem_raw = getattr(world_frame, "mem", None)
            if mem_raw is None:
                mem_raw = getattr(world_frame, "mem_prev", None)
            mem_prev = (
                np.asarray(mem_raw, dtype=np.float32)[None, :]
                if mem_raw is not None
                else np.zeros((1, self.d_mem), dtype=np.float32)
            )
            turn_i = int(world_frame.turn)
            emw = getattr(world_frame, "effective_map_w", None)
            if callable(emw):
                map_w = int(emw())
            elif emw is not None:
                map_w = int(emw)
            else:
                map_w = int(getattr(world_frame, "map_w", 0) or 0)

        turn = np.array([turn_i], dtype=np.float32)
        diff_arr = np.array([int(diff_id)], dtype=np.float32)
        wl, c20, c50 = self.predict_batch(
            wf, wt, wm, qr, wrel, mem_prev, turn, diff_arr, map_w=map_w
        )
        wl_f = float(wl[0])
        c20_f = float(c20[0])
        c50_f = float(c50[0]) if c50 is not None else c20_f
        return {
            "critic_win_logit": round(wl_f, 5),
            "critic_p_win": round(float(_sigmoid(np.array([wl_f]))[0]), 5),
            "critic_cap20_logit": round(c20_f, 5),
            "critic_p_cap20": round(float(_sigmoid(np.array([c20_f]))[0]), 5),
            "critic_cap50_logit": round(c50_f, 5),
            "critic_p_cap50": round(float(_sigmoid(np.array([c50_f]))[0]), 5),
            "critic_turn": turn_i,
        }

    def score_fct1_last_world(self, fct1_path: Path | str, *, diff_id: int) -> Optional[Dict[str, float]]:
        """Decode ONLY the last Seat-0 FoW world frame from `fct1_path` and score it in pure NumPy."""
        frame = read_last_world_frame_from_fct1(fct1_path)
        if frame is None:
            return None
        return self.score_world_frame(frame, diff_id=diff_id)


def _unpack_rel_2bit_np(rel_packed: np.ndarray, l_w: int) -> np.ndarray:
    p = np.asarray(rel_packed, dtype=np.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    flat = np.stack((b0, b1, b2, b3), axis=-1).reshape(-1)
    return flat[: l_w * l_w].reshape(l_w, l_w).astype(np.int64)


def read_last_world_frame_from_fct1(fct1_path: Path | str, *, seat_filter: int = 0) -> Optional[Dict[str, Any]]:
    """Zero-PyTorch fast scanner returning the last Seat-0 `FCT1_FRAME_WORLD` dict from `.fct1`."""
    p = Path(fct1_path)
    if not p.is_file() or p.stat().st_size < _HDR.size:
        return None
    raw = gzip.open(p, "rb").read() if str(p).endswith(".gz") else p.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < _HDR.size:
        return None
    magic, ver, dw, dc, fdtype, flags = _HDR.unpack_from(mv, 0)
    if magic != _FCT1_MAGIC or ver != _FCT1_VERSION or dw not in _D_WORLD_IN_SUPPORTED or dc != _D_CAND_IN:
        return None
    is_varlen = (int(flags) & _FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    is_fp16 = fdtype == _FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (_D_MEM + _N_PLANS) * f_sz
    act_feat_bytes = _D_ACT_IN * f_sz

    pos = _HDR.size
    last_meta: Optional[Tuple[int, int, int, int, int, int, int, int, int]] = None
    while pos + 4 <= n_bytes:
        (ftype,) = _FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == _FCT1_FRAME_WORLD:
            if pos + _WMETA.size > n_bytes:
                break
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, l_world_byte = _WMETA.unpack_from(mv, pos)
            body_pos = pos + _WMETA.size
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in _VALID_WORLD_BUCKETS) else _L_WORLD_DEFAULT
            hex_qr_bytes = l_w * 4
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + hex_qr_bytes + rel_packed_bytes
            if body_pos + world_fixed_tail > n_bytes:
                break
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=body_pos + l_w)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * int(dw) * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            frame_end = body_pos + world_fixed_tail + feat_bytes + extra
            if frame_end > n_bytes:
                break
            if int(seat) == int(seat_filter):
                last_meta = (body_pos, int(turn), int(map_w), int(wrap_x), l_w, n_active, int(has_mp), int(dw), int(w_epoch))
            pos = frame_end
        elif ftype == _FCT1_FRAME_DECISION:
            if pos + _DMETA.size + act_feat_bytes > n_bytes:
                break
            _turn, _seat, _sub, _ist, _orig, num_cands, _wep, _aq, _ar, _ch, _res, _lp, _ve = _DMETA.unpack_from(mv, pos)
            pos += _DMETA.size
            cands_bytes = int(num_cands) * (1 + ptr_sz + 4 + _D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            pos += act_feat_bytes + cands_bytes
        elif ftype == _FCT1_FRAME_OUTCOME:
            if pos + _OUTCOME.size > n_bytes:
                break
            pos += _OUTCOME.size
        else:
            break

    if last_meta is None:
        return None
    body_pos, turn, map_w, wrap_x, l_w, n_active, has_mp, dw_i, w_epoch = last_meta
    hex_qr_bytes = l_w * 4
    rel_packed_bytes = (l_w * l_w + 3) // 4
    p_cur = body_pos
    type_id = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=p_cur).copy()
    p_cur += l_w
    mask = (np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=p_cur) != 0).copy()
    p_cur += l_w
    hex_qr = np.frombuffer(mv, dtype="<i2", count=l_w * 2, offset=p_cur).reshape(l_w, 2).copy()
    p_cur += hex_qr_bytes
    rel_packed = np.frombuffer(mv, dtype=np.uint8, count=rel_packed_bytes, offset=p_cur).copy()
    p_cur += rel_packed_bytes
    feat = np.zeros((l_w, dw_i), dtype=np.float32)
    if n_active > 0:
        av = np.frombuffer(mv, dtype=f_dt, count=n_active * dw_i, offset=p_cur)
        feat[mask] = av.astype(np.float32, copy=False).reshape(n_active, dw_i)
        p_cur += n_active * dw_i * f_sz
    mem = np.zeros((_D_MEM,), dtype=np.float32)
    if has_mp != 0:
        mem = np.frombuffer(mv, dtype=f_dt, count=_D_MEM, offset=p_cur).astype(np.float32).copy()
    return {
        "world_epoch_id": w_epoch,
        "turn": turn,
        "map_w": int(map_w) if (wrap_x != 0 and map_w > 0) else 0,
        "world_len": l_w,
        "world_feat": feat,
        "world_type": type_id,
        "world_mask": mask,
        "world_hex_qr": hex_qr,
        "world_rel": _unpack_rel_2bit_np(rel_packed, l_w),
        "mem": mem,
    }
