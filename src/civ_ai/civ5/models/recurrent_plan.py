"""Unified Recurrent `[PLAN]` Wrapper & Turn-Level Policy Gradient for PureCivFormer.

Fixes the unused per-turn `[PLAN]` bottleneck in `PureCivFormer` cleanly without any
per-subsystem adapters/plugins and without mutating `pure_civformer.py` or `.cvfc v1`:

  1. `RecurrentPlanPureCivFormer(nn.Module)`:
     - Wraps an existing `PureCivFormer` instance and reuses its exact `plan_fc1`,
       `plan_fc2`, and `plan_basis` tensors (`WORLD_SLOT_PLAN = 2`) plus a single
       tiny learned scalar FoW revision gate `plan_gate: Linear(D + d_mem + N_PLANS, 1)`
       (only 203 floats for `D=128, d_mem=64, N_PLANS=10`).
     - Supports two clean multi-turn strategic commitment modes across turns alongside `[MEM]`:
         * `"interval"`: Holds the committed 10-way posture for `commit_interval` turns
           (default 10) and revises immediately on FoW emergencies (`cap_risk_20t` spike,
           learned `plan_gate > fow_gate_threshold`, or explicit `fow_emergency` flag).
         * `"gate"`: Continuous differentiable gated recurrence
               `g_t = sigmoid(plan_gate([h_emp_raw_t, mem_t, prev_plan_t]))`
               `plan_probs_t = (1 - g_t) * plan_probs_{t-1} + g_t * fresh_plan_probs_t`
     - Exact step-0 parity (`max_abs_diff == 0.0 < 1e-6`) with frozen base `PureCivFormer`
       whenever `plan_state` is uninitialized (turn 0) or `gate=1.0`.
     - Zero `.cvfc v1` tensor sprawl: `export_cvfc_binary(wrapper.base, ...)` exports
       standard `.cvfc v1` (`arch_type=0`) unchanged.

  2. `compute_plan_pg_loss(...)`:
     - Direct turn-level policy-gradient (or PPO-clipped) loss for `[PLAN]` driven by
       existing `V_win` / GAE turn advantages + entropy bonus so `plan_fc1`, `plan_fc2`,
       `plan_basis`, and `plan_gate` learn genuine multi-turn empire strategy (war posture
       vs peace macro vs Space closing) instead of being discarded as `_plan`.

  3. `cpp_recurrent_plan_spec()`:
     - Crisp ~25-line C++14 state-carry specification for `cpp/policy/CivFullControlNet.h`
       persisting `plan_probs[NUM_PLAN_CATS]` alongside `mem[MAX_D_MEM]` with bit-exact
       determinism and zero `.cvfc v1` format changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import torch as _torch

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from civ_ai.civ5.models.pure_civformer import (
        NUM_WORLD_TYPES,
        WORLD_SLOT_EMP,
        WORLD_SLOT_MEM,
        WORLD_SLOT_PLAN,
        PureCivFormer,
        compute_hex_bias_indices,
        world_side_to_rel_matrix,
    )

    _HAS_TORCH: bool = True
except ImportError:  # pragma: no cover - CPU-only controller without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    NUM_WORLD_TYPES = 16
    WORLD_SLOT_EMP = 0
    WORLD_SLOT_MEM = 1
    WORLD_SLOT_PLAN = 2
    PureCivFormer = Any  # type: ignore[misc,assignment]
    compute_hex_bias_indices = None  # type: ignore[assignment]
    world_side_to_rel_matrix = None  # type: ignore[assignment]
    _HAS_TORCH = False

_NNModuleBase = nn.Module if _HAS_TORCH else object

if TYPE_CHECKING:
    ArrayLike = Union[np.ndarray, _torch.Tensor, Sequence[float]]
else:
    ArrayLike = Any

__all__ = [
    "PlanState",
    "RecurrentPlanPureCivFormer",
    "compute_plan_pg_loss",
    "compute_smdp_plan_advantages",
    "cpp_recurrent_plan_spec",
]

# Canonical EmpireFeatIndex offsets in world_feat[:, 0, :] (exact match with CivFullControlCore.h)
_EMP_EF_CITIES_LOG: int = 2     # log1p(numCities) / 3.0f
_EMP_EF_AT_WAR_COUNT: int = 15  # clamp(numMajorWars / 4.0f, 0, 2)


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)

# Default gate bias: sigmoid(-2.1972246) == 0.10 -> ~10-turn commitment time constant
# while staying safely below the 0.50 FoW emergency threshold on peaceful turns.
DEFAULT_GATE_INIT_BIAS: float = -2.1972245773362196


@dataclass
class PlanState:
    """Recurrent turn-level `[PLAN]` state carried alongside `[MEM]` across turns."""

    plan_probs: torch.Tensor
    turns_held: torch.Tensor
    initialized: torch.Tensor
    last_gate: Optional[torch.Tensor] = None
    last_revised: Optional[torch.Tensor] = None
    last_cap_risk: Optional[torch.Tensor] = None

    def detach(self) -> "PlanState":
        """Detach all tensors for truncated BPTT across rollout chunks."""
        return PlanState(
            plan_probs=self.plan_probs.detach(),
            turns_held=self.turns_held.detach(),
            initialized=self.initialized.detach(),
            last_gate=None if self.last_gate is None else self.last_gate.detach(),
            last_revised=None if self.last_revised is None else self.last_revised.detach(),
            last_cap_risk=None if self.last_cap_risk is None else self.last_cap_risk.detach(),
        )

    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "PlanState":
        """Move carried state tensors to `device` (and float tensors to `dtype` if given)."""
        return PlanState(
            plan_probs=self.plan_probs.to(device=device, dtype=dtype),
            turns_held=self.turns_held.to(device=device),
            initialized=self.initialized.to(device=device),
            last_gate=None if self.last_gate is None else self.last_gate.to(device=device, dtype=dtype),
            last_revised=None if self.last_revised is None else self.last_revised.to(device=device),
            last_cap_risk=None if self.last_cap_risk is None else self.last_cap_risk.to(device=device, dtype=dtype),
        )

    def reset_done(self, done_mask: torch.Tensor) -> "PlanState":
        """Reset finished environments (`done_mask[b] == True`) back to step-0 state."""
        done = done_mask.to(device=self.plan_probs.device, dtype=torch.bool).view(-1)
        n_plans = self.plan_probs.shape[-1]
        uniform = torch.full_like(self.plan_probs, 1.0 / float(n_plans))
        zeros_l = torch.zeros_like(self.turns_held)
        false_b = torch.zeros_like(self.initialized)
        return PlanState(
            plan_probs=torch.where(done.unsqueeze(-1), uniform, self.plan_probs),
            turns_held=torch.where(done, zeros_l, self.turns_held),
            initialized=torch.where(done, false_b, self.initialized),
            last_gate=(
                None
                if self.last_gate is None
                else torch.where(done, torch.zeros_like(self.last_gate), self.last_gate)
            ),
            last_revised=(
                None
                if self.last_revised is None
                else torch.where(done, false_b, self.last_revised)
            ),
            last_cap_risk=(
                None
                if self.last_cap_risk is None
                else torch.where(done, torch.zeros_like(self.last_cap_risk), self.last_cap_risk)
            ),
        )


class RecurrentPlanPureCivFormer(_NNModuleBase):
    """Unified multi-turn `[PLAN]` commitment wrapper around `PureCivFormer`.

    Adds zero per-subsystem plugins and zero `.cvfc v1` tensor sprawl: all 15 subsystems
    read the exact same carried `[PLAN]` token at `WORLD_SLOT_PLAN = 2` through the
    existing unified World Self-Attention Encoder and Action Cross-Attention Decoder.
    """

    def __init__(
        self,
        base: PureCivFormer,
        *,
        commit_mode: Literal["interval", "gate"] = "interval",
        commit_interval: int = 10,
        fow_risk_threshold: float = 0.35,
        fow_risk_spike: float = 0.20,
        fow_gate_threshold: float = 0.50,
        gate_init_bias: float = DEFAULT_GATE_INIT_BIAS,
        allow_risk_override_in_gate: bool = True,
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("RecurrentPlanPureCivFormer requires PyTorch, which is not installed")
        super().__init__()
        if not isinstance(base, PureCivFormer):
            raise TypeError(f"Expected base to be PureCivFormer, got {type(base).__name__}")
        if commit_mode not in ("interval", "gate"):
            raise ValueError(f"commit_mode must be 'interval' or 'gate', got {commit_mode!r}")
        if int(commit_interval) < 1:
            raise ValueError(f"commit_interval must be >= 1, got {commit_interval}")

        self.base = base
        self.commit_mode: Literal["interval", "gate"] = commit_mode
        self.commit_interval: int = int(commit_interval)
        self.fow_risk_threshold: float = float(fow_risk_threshold)
        self.fow_risk_spike: float = float(fow_risk_spike)
        self.fow_gate_threshold: float = float(fow_gate_threshold)
        self.allow_risk_override_in_gate: bool = bool(allow_risk_override_in_gate)

        # Single tiny learned scalar FoW revision gate: [emp_t, mem_t, prev_plan_t] -> 1
        gate_in_dim = base.d_model + base.d_mem + base.n_plans
        self.plan_gate = nn.Linear(gate_in_dim, 1)
        nn.init.zeros_(self.plan_gate.weight)
        nn.init.constant_(self.plan_gate.bias, float(gate_init_bias))

        self._last_plan_logits: Optional[torch.Tensor] = None
        self._last_fresh_plan_logits: Optional[torch.Tensor] = None
        self._last_plan_state: Optional[PlanState] = None

    @property
    def d_model(self) -> int:
        return self.base.d_model

    @property
    def d_mem(self) -> int:
        return self.base.d_mem

    @property
    def n_plans(self) -> int:
        return self.base.n_plans

    @property
    def n_subsystems(self) -> int:
        return self.base.n_subsystems

    @property
    def l_world(self) -> int:
        return self.base.l_world

    def extra_gate_param_count(self) -> int:
        """Parameter count added beyond base `PureCivFormer` (exact: D + d_mem + N_PLANS + 1)."""
        return sum(p.numel() for p in self.plan_gate.parameters())

    def iter_inference_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Delegate to `base.iter_inference_tensors()` so `.cvfc v1` stays 100% untouched."""
        return self.base.iter_inference_tensors()

    def init_plan_state(
        self,
        batch_size: int,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> PlanState:
        """Create an uninitialized step-0 `PlanState` matching base `PureCivFormer` on turn 0."""
        eff_dtype = torch.float32 if dtype is None else dtype
        dev = device if device is not None else self.base.plan_basis.device
        return PlanState(
            plan_probs=torch.full(
                (batch_size, self.n_plans),
                1.0 / float(self.n_plans),
                device=dev,
                dtype=eff_dtype,
            ),
            turns_held=torch.zeros(batch_size, device=dev, dtype=torch.long),
            initialized=torch.zeros(batch_size, device=dev, dtype=torch.bool),
            last_gate=None,
            last_revised=None,
            last_cap_risk=None,
        )

    @staticmethod
    def sample_plan_index(
        plan_logits: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample (or argmax) a discrete posture index from `plan_logits [..., N_PLANS]`.

        Returns `(chosen_plan_idx [...], chosen_log_prob [...])` in fp32.
        """
        log_probs = F.log_softmax(plan_logits.float(), dim=-1)
        if deterministic:
            chosen = log_probs.argmax(dim=-1)
        else:
            probs = log_probs.exp()
            flat_probs = probs.reshape(-1, probs.shape[-1])
            chosen = torch.multinomial(flat_probs, num_samples=1).squeeze(-1).reshape(probs.shape[:-1])
        chosen_lp = log_probs.gather(dim=-1, index=chosen.unsqueeze(-1)).squeeze(-1)
        return chosen, chosen_lp

    def _compute_recurrent_plan(
        self,
        h_emp_raw: torch.Tensor,
        mem: torch.Tensor,
        plan_state: Optional[PlanState],
        *,
        commit_mode: Optional[Literal["interval", "gate"]] = None,
        cap_risk_20t: Optional[torch.Tensor] = None,
        fow_emergency: Optional[torch.Tensor] = None,
        gate: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, PlanState]:
        """Compute carried/revised `[PLAN]` distribution, effective logits, and next `PlanState`."""
        B = h_emp_raw.shape[0]
        device = h_emp_raw.device
        dtype = h_emp_raw.dtype
        mode = self.commit_mode if commit_mode is None else commit_mode
        if mode not in ("interval", "gate"):
            raise ValueError(f"commit_mode must be 'interval' or 'gate', got {mode!r}")

        # Exact base PureCivFormer fresh [PLAN] computation
        fresh_plan_logits = self.base.plan_fc2(
            F.silu(self.base.plan_fc1(torch.cat([h_emp_raw, mem], dim=-1)))
        )
        fresh_plan_probs_f32 = F.softmax(fresh_plan_logits.float(), dim=-1)

        if plan_state is None:
            initialized = torch.zeros(B, device=device, dtype=torch.bool)
            turns_held = torch.zeros(B, device=device, dtype=torch.long)
            prev_probs_f32 = fresh_plan_probs_f32.detach()
            prev_cap_risk: Optional[torch.Tensor] = None
        else:
            initialized = plan_state.initialized.to(device=device, dtype=torch.bool).view(B)
            turns_held = plan_state.turns_held.to(device=device, dtype=torch.long).view(B)
            prev_probs_f32 = plan_state.plan_probs.to(device=device, dtype=torch.float32)
            prev_cap_risk = (
                None
                if plan_state.last_cap_risk is None
                else plan_state.last_cap_risk.to(device=device, dtype=torch.float32).view(B)
            )

        is_step0 = ~initialized

        # Learned 1-scalar FoW revision gate g_t = sigmoid(plan_gate([emp_t, mem_t, prev_plan_t]))
        gate_dtype = self.plan_gate.weight.dtype
        gate_in = torch.cat(
            [
                h_emp_raw.to(dtype=gate_dtype),
                mem.to(dtype=gate_dtype),
                prev_probs_f32.to(dtype=gate_dtype),
            ],
            dim=-1,
        )
        g_learned = torch.sigmoid(self.plan_gate(gate_in).squeeze(-1).float())  # [B]

        # FoW threat / emergency detection
        cap_risk_prob: Optional[torch.Tensor] = None
        risk_emergency = torch.zeros(B, device=device, dtype=torch.bool)
        if cap_risk_20t is not None:
            cap_risk_prob = cap_risk_20t.to(device=device, dtype=torch.float32).view(B)
            risk_high = cap_risk_prob > self.fow_risk_threshold
            if prev_cap_risk is not None:
                risk_spike = (cap_risk_prob - prev_cap_risk) >= self.fow_risk_spike
            else:
                risk_spike = torch.zeros(B, device=device, dtype=torch.bool)
            risk_emergency = risk_high | risk_spike

        ext_emergency = torch.zeros(B, device=device, dtype=torch.bool)
        if fow_emergency is not None:
            ext_emergency = fow_emergency.to(device=device, dtype=torch.bool).view(B)

        if mode == "gate":
            if gate is not None:
                g_raw = torch.full((B,), float(gate), device=device, dtype=torch.float32).clamp(0.0, 1.0)
            else:
                g_raw = g_learned

            force_open = is_step0 | ext_emergency
            if self.allow_risk_override_in_gate:
                force_open = force_open | risk_emergency

            g_eff = torch.where(force_open, torch.ones_like(g_raw), g_raw)
            exact_fresh = force_open | (g_eff >= 1.0 - 1e-7)

            blended_f32 = (
                (1.0 - g_eff.unsqueeze(-1)) * prev_probs_f32
                + g_eff.unsqueeze(-1) * fresh_plan_probs_f32
            )
            blended_norm = blended_f32 / blended_f32.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            # Bit-exact fresh passthrough on step 0 or gate==1.0
            plan_probs_f32 = torch.where(exact_fresh.unsqueeze(-1), fresh_plan_probs_f32, blended_norm)
            eff_plan_logits = torch.where(
                exact_fresh.unsqueeze(-1),
                fresh_plan_logits.float(),
                torch.log(blended_norm.clamp_min(1e-8)),
            )
            revised = force_open | (g_eff > self.fow_gate_threshold)
            turns_held_next = torch.where(revised, torch.ones_like(turns_held), turns_held + 1)
        else:
            # Turn-interval commitment with FoW emergency revision
            interval_due = turns_held >= self.commit_interval
            gate_emergency = g_learned > self.fow_gate_threshold
            if gate is not None:
                should_revise = is_step0 | torch.full(
                    (B,), float(gate) > 0.5, device=device, dtype=torch.bool
                )
            else:
                should_revise = is_step0 | interval_due | risk_emergency | gate_emergency | ext_emergency

            plan_probs_f32 = torch.where(
                should_revise.unsqueeze(-1), fresh_plan_probs_f32, prev_probs_f32
            )
            eff_plan_logits = torch.where(
                should_revise.unsqueeze(-1),
                fresh_plan_logits.float(),
                torch.log(prev_probs_f32.clamp_min(1e-8)),
            )
            g_eff = torch.where(should_revise, torch.ones_like(g_learned), torch.zeros_like(g_learned))
            revised = should_revise
            turns_held_next = torch.where(should_revise, torch.ones_like(turns_held), turns_held + 1)

        next_plan_state = PlanState(
            plan_probs=plan_probs_f32,
            turns_held=turns_held_next,
            initialized=torch.ones(B, device=device, dtype=torch.bool),
            last_gate=g_eff,
            last_revised=revised,
            last_cap_risk=cap_risk_prob if cap_risk_prob is not None else prev_cap_risk,
        )
        return plan_probs_f32.to(dtype=dtype), eff_plan_logits, fresh_plan_logits, next_plan_state

    def encode_world(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        plan_state: Optional[PlanState] = None,
        *,
        world_side: Optional[torch.Tensor] = None,
        map_w: int = 0,
        masked_token_bool: Optional[torch.Tensor] = None,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
        commit_mode: Optional[Literal["interval", "gate"]] = None,
        cap_risk_20t: Optional[torch.Tensor] = None,
        fow_emergency: Optional[torch.Tensor] = None,
        gate: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, PlanState]:
        """Run World Self-Attention Encoder with persistent multi-turn `[PLAN]` state.

        Returns:
            `(H_world [B, L, D], mem_next [B, d_mem], plan_probs [B, N_PLANS], next_plan_state)`
        """
        base = self.base
        if world_rel is None:
            if world_side is None:
                raise ValueError("encode_world requires either world_rel or world_side")
            world_rel = world_side_to_rel_matrix(
                world_side, world_mask=world_mask, lut=base._world_side_rel_lut
            )

        B, L, _ = world_feat.shape
        device = world_feat.device
        dtype = world_feat.dtype
        eff_sdpa = base.use_sdpa if use_sdpa is None else use_sdpa

        if mem_prev is None:
            mem = torch.zeros(B, base.d_mem, device=device, dtype=dtype)
        else:
            mem = mem_prev.to(device=device, dtype=dtype)

        # Project raw world entity features identically to PureCivFormer._build_world_input_tokens
        tok = base.world_in_fc2(F.silu(base.world_in_fc1(world_feat)))

        if masked_token_bool is not None:
            m_tok = masked_token_bool.to(device=device, dtype=torch.bool).unsqueeze(-1)
            mask_emb = base.training_heads.mask_token_emb.to(device=device, dtype=tok.dtype).view(1, 1, -1)
            tok = torch.where(m_tok, mask_emb.expand_as(tok), tok)

        h_emp_raw = tok[:, WORLD_SLOT_EMP, :]
        h_mem_tok = base.mem_to_tok(mem)

        plan_probs, eff_plan_logits, fresh_plan_logits, next_plan_state = self._compute_recurrent_plan(
            h_emp_raw=h_emp_raw,
            mem=mem,
            plan_state=plan_state,
            commit_mode=commit_mode,
            cap_risk_20t=cap_risk_20t,
            fow_emergency=fow_emergency,
            gate=gate,
        )
        h_plan_tok = torch.matmul(plan_probs, base.plan_basis.to(dtype=dtype))

        if L > WORLD_SLOT_PLAN:
            tok = torch.cat(
                [
                    tok[:, :WORLD_SLOT_MEM, :],
                    h_mem_tok.unsqueeze(1),
                    h_plan_tok.unsqueeze(1),
                    tok[:, WORLD_SLOT_PLAN + 1 :, :],
                ],
                dim=1,
            )
        elif L > WORLD_SLOT_MEM:
            tok = torch.cat([tok[:, :WORLD_SLOT_MEM, :], h_mem_tok.unsqueeze(1)], dim=1)

        type_idx = world_type.to(dtype=torch.long).clamp(0, NUM_WORLD_TYPES - 1)
        x = base.world_in_norm(tok + base.world_type_emb(type_idx))
        x = x * world_mask.to(dtype=dtype).unsqueeze(-1)

        self._last_plan_logits = eff_plan_logits
        self._last_fresh_plan_logits = fresh_plan_logits
        self._last_plan_state = next_plan_state
        base._last_plan_logits = eff_plan_logits

        b_dist, b_dir = compute_hex_bias_indices(world_hex_qr, world_hex_qr, map_w=map_w)
        attns: List[torch.Tensor] = []
        for blk in base.world_blocks:
            x, attn = blk(
                x,
                world_mask,
                b_dist,
                b_dir,
                world_rel,
                return_attn=capture_attn,
                use_sdpa=eff_sdpa,
            )
            if capture_attn and attn is not None:
                attns.append(attn)
        base._last_world_attns = attns

        H_world = base.world_final_norm(x) * world_mask.to(dtype=x.dtype).unsqueeze(-1)
        pma_summary = base.world_pma(H_world, world_mask, use_sdpa=eff_sdpa)
        base._last_pma_summary = pma_summary
        gru_in = torch.cat([H_world[:, WORLD_SLOT_EMP, :], pma_summary], dim=-1)
        mem_next = base.mem_gru(gru_in.float(), mem.float()).to(dtype=H_world.dtype)

        # V18 live mem_next residual injection (exact parity with PureCivFormer.encode_world)
        mem_tok_live = base.world_in_norm(base.mem_to_tok(mem_next))
        if H_world.shape[1] > WORLD_SLOT_MEM:
            h_mem_upd = (
                H_world[:, WORLD_SLOT_MEM, :] + mem_tok_live
            ) * world_mask[:, WORLD_SLOT_MEM].to(dtype=H_world.dtype).unsqueeze(-1)
            H_world = torch.cat(
                [
                    H_world[:, :WORLD_SLOT_MEM, :],
                    h_mem_upd.unsqueeze(1),
                    H_world[:, WORLD_SLOT_MEM + 1 :, :],
                ],
                dim=1,
            )
        return H_world, mem_next, plan_probs, next_plan_state

    def score_actions(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        map_w: int = 0,
        cand_feat_dropout: float = 0.0,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> torch.Tensor:
        """Delegate directly to `base.score_actions` — zero per-subsystem plugins."""
        return self.base.score_actions(
            H_world=H_world,
            world_mask=world_mask,
            world_hex_qr=world_hex_qr,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
            map_w=map_w,
            cand_feat_dropout=cand_feat_dropout,
            capture_attn=capture_attn,
            use_sdpa=use_sdpa,
        )

    def compute_critic_and_aux(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        mem_next: torch.Tensor,
        grad_scale_factor: float = 1.0,
        *,
        rl_critic_only: bool = False,
        include_cap_risk: bool = False,
        world_summary: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Delegate directly to `base.compute_critic_and_aux`."""
        return self.base.compute_critic_and_aux(
            H_world=H_world,
            world_mask=world_mask,
            mem_next=mem_next,
            grad_scale_factor=grad_scale_factor,
            rl_critic_only=rl_critic_only,
            include_cap_risk=include_cap_risk,
            world_summary=world_summary,
        )

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: Optional[torch.Tensor],
        mem_prev: Optional[torch.Tensor],
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        map_w: int = 0,
        with_training_heads: bool = False,
        grad_scale_factor: float = 1.0,
        *,
        plan_state: Optional[PlanState] = None,
        world_side: Optional[torch.Tensor] = None,
        use_sdpa: Optional[bool] = None,
        commit_mode: Optional[Literal["interval", "gate"]] = None,
        cap_risk_20t: Optional[torch.Tensor] = None,
        fow_emergency: Optional[torch.Tensor] = None,
        gate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Unified forward pass returning action logits, `[MEM]`, and persistent `[PLAN]` state."""
        H_world, mem_next, plan_probs, next_plan_state = self.encode_world(
            world_feat=world_feat,
            world_type=world_type,
            world_mask=world_mask,
            world_hex_qr=world_hex_qr,
            world_rel=world_rel,
            mem_prev=mem_prev,
            plan_state=plan_state,
            world_side=world_side,
            map_w=map_w,
            use_sdpa=use_sdpa,
            commit_mode=commit_mode,
            cap_risk_20t=cap_risk_20t,
            fow_emergency=fow_emergency,
            gate=gate,
        )
        logits = self.score_actions(
            H_world=H_world,
            world_mask=world_mask,
            world_hex_qr=world_hex_qr,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
            map_w=map_w,
            use_sdpa=use_sdpa,
        )
        out: Dict[str, Any] = {
            "logits": logits,
            "H_world": H_world,
            "mem_next": mem_next,
            "plan_probs": plan_probs,
            "plan_logits": self._last_plan_logits,
            "fresh_plan_logits": self._last_fresh_plan_logits,
            "plan_state": next_plan_state,
            "plan_gate": next_plan_state.last_gate,
            "plan_revised": next_plan_state.last_revised,
        }
        if with_training_heads:
            aux = self.compute_critic_and_aux(
                H_world,
                world_mask,
                mem_next,
                grad_scale_factor=grad_scale_factor,
            )
            out.update(aux)
            if cap_risk_20t is None and "cap_risk_20t_logit" in aux:
                next_plan_state.last_cap_risk = torch.sigmoid(aux["cap_risk_20t_logit"].detach().float())
        return out


def compute_plan_pg_loss(
    plan_logits: torch.Tensor,
    chosen_plan_idx: torch.Tensor,
    turn_advantages: torch.Tensor,
    entropy_coef: float = 0.01,
    *,
    mask: Optional[torch.Tensor] = None,
    old_log_probs: Optional[torch.Tensor] = None,
    clip_eps: Optional[float] = None,
    normalize_adv: bool = False,
    return_metrics: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Turn-level policy-gradient loss for `[PLAN]` driven by `V_win` / GAE advantages.

    Supports both `[B, N_PLANS]` and `[T, B, N_PLANS]` inputs, optional validity/revision
    `mask`, and optional PPO ratio clipping (`old_log_probs` + `clip_eps`). Runs in FP32
    under AMP so gradients flow cleanly into `plan_fc1`, `plan_fc2`, `plan_gate`, and
    (through multi-turn `[MEM]` recurrence or shared action loss) `plan_basis`.
    """
    with torch.amp.autocast(device_type=plan_logits.device.type, enabled=False):
        logits_f32 = plan_logits.float()
        n_plans = logits_f32.shape[-1]
        log_probs = F.log_softmax(logits_f32, dim=-1)
        probs = log_probs.exp()

        idx = chosen_plan_idx.to(device=plan_logits.device, dtype=torch.long).clamp(0, n_plans - 1)
        chosen_log_prob = log_probs.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_probs).sum(dim=-1)

        adv = turn_advantages.detach().to(device=plan_logits.device, dtype=torch.float32)
        if mask is not None:
            m = mask.to(device=plan_logits.device, dtype=torch.float32)
            valid_count = m.sum().clamp_min(1.0)
        else:
            m = None
            valid_count = torch.tensor(float(adv.numel()), device=plan_logits.device, dtype=torch.float32).clamp_min(1.0)

        if normalize_adv and adv.numel() > 1:
            if m is not None:
                mean = (adv * m).sum() / valid_count
                var = (((adv - mean) ** 2) * m).sum() / valid_count
            else:
                mean = adv.mean()
                var = adv.var(unbiased=False)
            adv = (adv - mean) / (var.sqrt() + 1e-8)

        clip_frac = torch.zeros((), device=plan_logits.device, dtype=torch.float32)
        if old_log_probs is not None and clip_eps is not None:
            old_lp = old_log_probs.detach().to(device=plan_logits.device, dtype=torch.float32)
            # Keep upper log-ratio unclamped up to 4.0 so standard PPO -min(ratio*adv, clip*adv)
            # preserves push-down gradients when adv < 0 and ratio > 1 + eps (clamping at log(1.2)
            # previously zeroed gradients for negative-advantage plans whenever ratio > 1.2).
            ratio = torch.exp((chosen_log_prob - old_lp).clamp(-4.0, 4.0))
            eps = float(clip_eps)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
            pg_elem = -torch.minimum(surr1, surr2)
            clipped = (ratio - 1.0).abs() > eps
            clip_frac = (
                (clipped.float() * m).sum() / valid_count
                if m is not None
                else clipped.float().mean()
            )
        else:
            pg_elem = -chosen_log_prob * adv

        loss_elem = pg_elem - float(entropy_coef) * entropy
        if m is not None:
            loss = (loss_elem * m).sum() / valid_count
            mean_pg = (pg_elem * m).sum() / valid_count
            mean_ent = (entropy * m).sum() / valid_count
            mean_lp = (chosen_log_prob * m).sum() / valid_count
        else:
            loss = loss_elem.mean()
            mean_pg = pg_elem.mean()
            mean_ent = entropy.mean()
            mean_lp = chosen_log_prob.mean()

        if not return_metrics:
            return loss
        return loss, {
            "plan_pg_loss": mean_pg.detach(),
            "plan_entropy": mean_ent.detach(),
            "plan_log_prob": mean_lp.detach(),
            "plan_clip_frac": clip_frac.detach(),
        }


def compute_smdp_plan_advantages(
    turn_rewards: ArrayLike,
    values: ArrayLike,
    turns: ArrayLike,
    dones: ArrayLike,
    episode_ids: Optional[ArrayLike] = None,
    *,
    sampled_revisions: Optional[ArrayLike] = None,
    plan_probs: Optional[ArrayLike] = None,
    world_feat_emp: Optional[ArrayLike] = None,
    commit_interval: int = 10,
    gamma: float = 0.9985,
    lam_opt: float = 0.0,
    value_agg: str = "first",
    at_war_feat_idx: int = _EMP_EF_AT_WAR_COUNT,
    cities_feat_idx: int = _EMP_EF_CITIES_LOG,
    plan_change_tol: float = 1e-4,
    persist_unchanged_min_frac: float = 0.25,
    bootstrap_truncated: bool = True,
) -> Tuple[Any, Any, Any]:
    """Compute exact SMDP option-level `[PLAN]` returns, advantages, and revision-boundary mask.

    Groups per-decision records into chronologically sorted `(episode_id, turn)` buckets
    (matching `compute_decision_level_turn_gae`), detects `[PLAN]` revision boundaries:
      - An explicit boolean sampled_revisions mask overrides all heuristics.
        Repeated draws count even when neither option nor mixture changes.
      - Otherwise (when valid `plan_probs [N, P]` is provided and non-start unchanged turn
        fraction within the episode >= `persist_unchanged_min_frac` (0.25)):
            Split turns at each observed change between adjacent decision rows
            (maximum absolute probability difference above plan_change_tol).
            A mid-turn emergency starts a new option immediately. Two revisions
            on one turn have zero elapsed time between them.
      - Fallback (legacy `.npz` without `plan_probs` or continuous EMA mode):
            `is_rev[b] = ep_start[b] | (turn[b] - last_rev_turn >= commit_interval)`
            `| (|at_war[b] - at_war[b-1]| > 1e-4) | (|n_cities[b] - n_cities[b-1]| > 1e-4)`
            using `world_feat_emp[:, 15]` (`EF_AT_WAR_COUNT`) and `world_feat_emp[:, 2]`
            (`EF_CITIES_LOG`).

    For each option, K is elapsed game turns to the next revision, or through
    the final observed turn inclusive. Missing turns have zero observed reward.
      - `G_opt = sum_b gamma^(turn[b]-turn[start]) * r_b + gamma^K * V(next)`
      - `A_opt = (G_opt - V(s_{b_m})) + nonterm * gamma^K * lam_opt^max(1,K) * A_opt_{m+1}`
      - `opt_ret = A_opt + V(s_{b_m})` (identically equals `G_opt` when `lam_opt == 0.0`)

    Writes `opt_adv`, `opt_ret`, and `rev_mask = True` ONLY at `first_dec[b_m]`; all
    non-boundary decisions remain `0.0` / `False`. Pure-NumPy core that preserves
    `torch.Tensor` container type, dtype, and device when `turn_rewards` is a Tensor.
    """
    gamma_f = float(gamma)
    lam_f = float(lam_opt)
    interval_i = int(commit_interval)
    tol_f = float(plan_change_tol)
    if not (0.0 <= gamma_f <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"lam_opt must be in [0, 1], got {lam_opt}")
    if interval_i < 1:
        raise ValueError(f"commit_interval must be >= 1, got {commit_interval}")
    if value_agg not in ("first", "mean"):
        raise ValueError(f"value_agg must be 'first' or 'mean', got {value_agg!r}")

    is_torch = _is_torch_tensor(turn_rewards)
    out_device = turn_rewards.device if is_torch else None
    out_torch_dtype = (
        turn_rewards.dtype
        if (is_torch and turn_rewards.is_floating_point())
        else (torch.float32 if _HAS_TORCH else None)
    )

    if is_torch:
        r_np = turn_rewards.detach().cpu().numpy().astype(np.float64, copy=False)
        out_np_dtype = np.float32
    else:
        r_raw = np.asarray(turn_rewards)
        out_np_dtype = np.float64 if r_raw.dtype == np.float64 else np.float32
        r_np = r_raw.astype(np.float64, copy=False)

    v_np = (
        values.detach().cpu().numpy().astype(np.float64, copy=False)
        if _is_torch_tensor(values)
        else np.asarray(values, dtype=np.float64)
    )
    t_np = (
        turns.detach().cpu().numpy().astype(np.int64, copy=False)
        if _is_torch_tensor(turns)
        else np.asarray(turns, dtype=np.int64)
    )
    d_np = (
        dones.detach().cpu().numpy().astype(np.bool_, copy=False)
        if _is_torch_tensor(dones)
        else np.asarray(dones, dtype=np.bool_)
    )

    if r_np.ndim != 1 or v_np.ndim != 1 or t_np.ndim != 1 or d_np.ndim != 1:
        raise ValueError(
            f"turn_rewards, values, turns, dones must be 1D, got shapes "
            f"{r_np.shape}, {v_np.shape}, {t_np.shape}, {d_np.shape}"
        )
    n = int(r_np.shape[0])
    if v_np.shape != (n,) or t_np.shape != (n,) or d_np.shape != (n,):
        raise ValueError("All per-decision inputs must have identical length")

    if n == 0:
        if is_torch:
            return (
                torch.empty((0,), dtype=out_torch_dtype, device=out_device),
                torch.empty((0,), dtype=out_torch_dtype, device=out_device),
                torch.empty((0,), dtype=torch.bool, device=out_device),
            )
        return (
            np.empty((0,), dtype=out_np_dtype),
            np.empty((0,), dtype=out_np_dtype),
            np.empty((0,), dtype=np.bool_),
        )

    if episode_ids is None:
        ep_np = np.zeros((n,), dtype=np.int64)
    else:
        ep_np = (
            episode_ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
            if _is_torch_tensor(episode_ids)
            else np.asarray(episode_ids, dtype=np.int64).reshape(-1)
        )
        if ep_np.shape[0] != n:
            raise ValueError(f"episode_ids length {ep_np.shape[0]} != decision length {n}")

    pp_np: Optional[np.ndarray] = None
    if plan_probs is not None:
        pp_np = (
            plan_probs.detach().cpu().numpy().astype(np.float64, copy=False)
            if _is_torch_tensor(plan_probs)
            else np.asarray(plan_probs, dtype=np.float64)
        )
        if pp_np.ndim != 2 or pp_np.shape[0] != n or pp_np.shape[1] < 1:
            raise ValueError(f"Expected plan_probs shape ({n}, P>=1), got {pp_np.shape}")

    wf_emp_np: Optional[np.ndarray] = None
    if world_feat_emp is not None:
        wf_raw = (
            world_feat_emp.detach().cpu().numpy().astype(np.float64, copy=False)
            if _is_torch_tensor(world_feat_emp)
            else np.asarray(world_feat_emp, dtype=np.float64)
        )
        if wf_raw.ndim == 3 and wf_raw.shape[0] == n and wf_raw.shape[1] >= 1:
            wf_emp_np = wf_raw[:, 0, :]
        elif wf_raw.ndim == 2 and wf_raw.shape[0] == n:
            wf_emp_np = wf_raw
        else:
            raise ValueError(f"Expected world_feat_emp shape ({n}, D) or ({n}, L, D), got {wf_raw.shape}")

    # Group decisions into chronologically sorted (episode_id, turn) buckets
    ep_order: Dict[int, int] = {}
    for eid in ep_np.tolist():
        if eid not in ep_order:
            ep_order[eid] = len(ep_order)
    ep_rank = np.array([ep_order[eid] for eid in ep_np.tolist()], dtype=np.int64)
    sort_idx = np.lexsort((t_np, ep_rank))
    ep_sorted = ep_np[sort_idx]
    t_sorted = t_np[sort_idx]

    is_new = np.empty((n,), dtype=np.bool_)
    is_new[0] = True
    if n > 1:
        is_new[1:] = (ep_sorted[1:] != ep_sorted[:-1]) | (t_sorted[1:] != t_sorted[:-1])
    # Detect terminal turns before splitting. Some collectors repeat done
    # on every decision of a terminal turn, including before a revision.
    turns_start = np.flatnonzero(is_new)
    turn_done = np.logical_or.reduceat(d_np[sort_idx], turns_start)
    turn_ep = ep_sorted[turns_start]
    starts = np.r_[True, (turn_ep[1:] != turn_ep[:-1]) | turn_done[:-1]]
    episodes = np.flatnonzero(starts)
    ep_rows = turns_start[episodes]
    revisions = np.zeros(n, dtype=bool)
    revisions[ep_rows] = True
    persistent = np.zeros(len(episodes), dtype=bool)
    if sampled_revisions is not None:
        draws = (sampled_revisions.detach().cpu().numpy()
                 if _is_torch_tensor(sampled_revisions) else np.asarray(sampled_revisions))
        if draws.shape != (n,) or draws.dtype.kind != "b":
            raise ValueError("sampled_revisions must be a boolean mask aligned with decisions")
        revisions = draws[sort_idx]
        # A filtered or truncated prefix can start with a held option. Give
        # credit only to logged draws, never to a synthetic episode start.
        persistent[:] = True
    elif pp_np is not None:
        # Classify persistence using the original turn starts only. Repeated
        # rows within a turn must not make an EMA episode look persistent.
        plans = pp_np[sort_idx]
        valid = np.isfinite(plans).all(axis=1) & (np.abs(plans.sum(axis=1) - 1.) < .1)
        for ei, (lo, hi) in enumerate(zip(episodes, [*episodes[1:], len(turns_start)])):
            rows = turns_start[lo:hi]
            if len(rows) < 2 or valid[rows].mean() <= .9:
                continue
            diff = np.max(np.abs(np.diff(plans[rows], axis=0)), axis=1)
            if (diff <= tol_f).mean() < persist_unchanged_min_frac:
                continue
            persistent[ei] = True
            start = rows[0]
            stop = turns_start[hi] if hi < len(turns_start) else n
            changes = np.max(np.abs(np.diff(plans[start:stop], axis=0)), axis=1)
            revisions[start + 1:stop] = ((changes > tol_f) & valid[start:stop - 1]
                                         & valid[start + 1:stop])

    # Retain per-turn discounting but sum only rewards belonging to each
    # contiguous plan segment. A change followed by a reversion still counts.
    bucket_starts = np.flatnonzero(is_new | revisions)
    n_buckets = len(bucket_starts)
    first_dec = sort_idx[bucket_starts]
    ends = np.r_[bucket_starts[1:], n]
    b_turn = t_np[first_dec]
    b_rew = np.add.reduceat(r_np[sort_idx], bucket_starts)
    b_val = v_np[first_dec] if value_agg == "first" else (
        np.add.reduceat(v_np[sort_idx], bucket_starts) / (ends - bucket_starts)
    )
    b_last_val = v_np[sort_idx[ends - 1]]
    b_wf = wf_emp_np[first_dec] if wf_emp_np is not None else None
    ep_starts_idx = np.searchsorted(bucket_starts, ep_rows)
    terminated = turn_done[np.r_[episodes[1:], len(turns_start)] - 1]
    is_rev = revisions[bucket_starts]
    for ei, (lo, hi) in enumerate(zip(ep_starts_idx, [*ep_starts_idx[1:], n_buckets])):
        if persistent[ei] or hi - lo <= 1:
            continue
        has_war_col = b_wf is not None and (0 <= int(at_war_feat_idx) < b_wf.shape[1])
        has_cities_col = b_wf is not None and (0 <= int(cities_feat_idx) < b_wf.shape[1])
        last_rev_turn = int(b_turn[lo])
        for b in range(lo + 1, hi):
            interval_due = (int(b_turn[b]) - last_rev_turn) >= interval_i
            war_chg = (
                bool(abs(float(b_wf[b, at_war_feat_idx]) - float(b_wf[b - 1, at_war_feat_idx])) > tol_f)
                if (has_war_col and b_wf is not None)
                else False
            )
            city_chg = (
                bool(abs(float(b_wf[b, cities_feat_idx]) - float(b_wf[b - 1, cities_feat_idx])) > tol_f)
                if (has_cities_col and b_wf is not None)
                else False
            )
            if interval_due or war_chg or city_chg:
                is_rev[b] = True
                last_rev_turn = int(b_turn[b])

    # Compute exact SMDP option returns and SMDP GAE per episode in FP64
    opt_adv = np.zeros((n,), dtype=np.float64)
    opt_ret = np.zeros((n,), dtype=np.float64)
    rev_mask = np.zeros((n,), dtype=np.bool_)

    n_eps = int(ep_starts_idx.size)

    for ei in range(n_eps):
        ep_lo = int(ep_starts_idx[ei])
        ep_hi = int(ep_starts_idx[ei + 1]) if (ei + 1 < n_eps) else n_buckets
        rev_buckets = [b for b in range(ep_lo, ep_hi) if bool(is_rev[b])]
        if not rev_buckets:
            continue
        m_cnt = len(rev_buckets)
        ep_terminated = bool(terminated[ei])
        next_a_opt = 0.0
        for m in range(m_cnt - 1, -1, -1):
            b_m = rev_buckets[m]
            b_next = rev_buckets[m + 1] if (m + 1 < m_cnt) else ep_hi
            has_next = b_next < ep_hi
            start_turn = int(b_turn[b_m])
            end_turn = int(b_turn[b_next]) if has_next else int(b_turn[ep_hi - 1]) + 1
            k_len = end_turn - start_turn
            disc = gamma_f ** k_len
            g_sum = sum(gamma_f ** (int(b_turn[b]) - start_turn) * float(b_rew[b])
                        for b in range(b_m, b_next))
            if has_next:
                g_opt = g_sum + disc * float(b_val[b_next])
                # Zero elapsed turns still cross one option boundary. In
                # particular lambda=0 must give a one-option TD target.
                trace = disc * lam_f ** max(1, k_len)
                a_opt = (g_opt - float(b_val[b_m])) + trace * next_a_opt
            elif bool(bootstrap_truncated) and not ep_terminated:
                # Bug #38 fix: non-terminal truncated episode boundary bootstraps V(s_{T_end})
                g_opt = g_sum + disc * float(b_last_val[ep_hi - 1])
                a_opt = g_opt - float(b_val[b_m])
            else:
                g_opt = g_sum
                a_opt = g_opt - float(b_val[b_m])

            dec_idx = int(first_dec[b_m])
            opt_adv[dec_idx] = a_opt
            opt_ret[dec_idx] = a_opt + float(b_val[b_m])
            rev_mask[dec_idx] = True
            next_a_opt = a_opt

    if is_torch:
        return (
            torch.from_numpy(opt_adv).to(device=out_device, dtype=out_torch_dtype),
            torch.from_numpy(opt_ret).to(device=out_device, dtype=out_torch_dtype),
            torch.from_numpy(rev_mask).to(device=out_device, dtype=torch.bool),
        )
    return (
        opt_adv.astype(out_np_dtype),
        opt_ret.astype(out_np_dtype),
        rev_mask,
    )


def cpp_recurrent_plan_spec() -> str:
    """Return the crisp ~25-line C++14 state-carry spec for `CivFullControlNet.h`.

    Zero `.cvfc v1` weight changes required: reuses existing `plan_fc1`, `plan_fc2`,
    `plan_basis`, `WorldEncodeCache::plan_probs[NUM_PLAN_CATS]` (10), and
    `WorldEncodeCache::mem[MAX_D_MEM]` (128) with bit-exact determinism.
    """
    return """\
// C++14 Recurrent-[PLAN] State Carry Spec for cpp/policy/CivFullControlNet.h
// Zero .cvfc v1 tensor changes! Persists plan_probs[10] alongside mem[128] (MAX_D_MEM).
//
// 1) WorldEncodeCache fields (alongside float mem[MAX_D_MEM] & plan_probs[NUM_PLAN_CATS]):
//      int32_t plan_turns_held;    // reset to 0 in WorldEncodeCache::Reset()
//      bool    plan_initialized;   // reset to false in WorldEncodeCache::Reset()
//
// 2) In PureCivFormerRuntime::EncodeWorldWithScratch(...) (~line 1957, replacing unconditional recompute):
const int32_t kPlanCommitInterval = 10;
const bool isFowEmergency =
    (cache.last_dirty_reason == DIRTY_DIPLO_WAR_PEACE) ||
    (cache.last_dirty_reason == DIRTY_ENEMY_REVEALED_4) ||
    (cache.last_dirty_reason == DIRTY_CITY_MUTATION);
const bool shouldRevisePlan =
    (!cache.plan_initialized) ||
    isFowEmergency ||
    (update_turn_mem && cache.plan_turns_held >= kPlanCommitInterval);
if (shouldRevisePlan) {
    float plan_in[MAX_D_MODEL + MAX_D_MEM];
    std::memcpy(plan_in, h_emp_raw, static_cast<size_t>(d) * sizeof(float));
    std::memcpy(plan_in + d, cache.mem, static_cast<size_t>(dm) * sizeof(float));
    kernels::Gemv(m_ptrs.plan_fc1_w, plan_in, m_ptrs.plan_fc1_b, tmp_h, d, d + dm);
    for (int j = 0; j < d; ++j) tmp_h[j] = detail::SiLUF(tmp_h[j]);
    kernels::Gemv(m_ptrs.plan_fc2_w, tmp_h, m_ptrs.plan_fc2_b, cache.plan_probs, np, d);
    kernels::SoftmaxInPlace(cache.plan_probs, np);
    cache.plan_initialized = true;
    cache.plan_turns_held  = 1;
} else if (update_turn_mem) {
    cache.plan_turns_held += 1;
}
// Existing lines 1966-1971 remain unchanged: Axpy(cache.plan_probs[c], plan_basis[c], sc.x_buf[SLOT_PLAN], d).
"""
