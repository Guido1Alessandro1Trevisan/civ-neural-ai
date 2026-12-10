"""Production Learner End-to-End Differential Oracle Test.

Exercises the ACTUAL production learner (`scripts/fc_real_bnw_rl.py`) and
`PureCivFormer` (`src/civ_ai/civ5/models/pure_civformer.py`) on a deterministic
36-row VarLen batch (`L in {64, 96}`, `SUB_UNIT_ORDER`, `SUB_CITY_PRODUCTION`,
`SUB_RESEARCH`, `SUB_POLICY_CIVICS`, `behavior_temp in {0.15, 0.25, 0.35}`,
real `episode_id`/`turn` structure):

  1. Actual production PPO loss gradient wrt `PureCivFormer` logits matches an
     independent FP64 central finite-difference oracle (`max_err < 1e-4`), and
     effective PG gradient magnitude is strictly temperature-invariant across
     `T=0.15` vs `T=0.35`.
  2. One real production optimizer step (`build_ppo_optimizer_param_groups` +
     `encode_world` + `score_actions` + `compute_critic_and_aux` +
     `compute_ppo_pg_row` + `hl_gauss_loss` + `compute_masked_cap_risk_bce_loss` +
     `compute_grouped_plan_aux_loss` + `opt.step()`) cleanly updates policy,
     critic, and aux parameters with finite gradients, preserves non-starved
     strategic-head gradient share (`SUB_RESEARCH`, `SUB_CITY_PRODUCTION`)
     despite `SUB_UNIT_ORDER` dominance, and keeps `v_win` HL-Gauss predictions
     strictly within `[-1.5, 3.8]`.
  3. End-to-end `save_critic_sidecar` + `load_critic_sidecar` round-trip and
     actual `fc_real_bnw_rl.main(["train", ...])` execution verifying that
     widening support range (`[-1.0, 3.3]` -> `[-1.5, 3.8]`) triggers
     `critic_warmfit_mode == "oof_2fold_support_range_changed"`, whereas loading
     a matching `[-1.5, 3.8]` sidecar takes `"skipped_sidecar_loaded"`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_real_bnw_rl as real_rl  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    N_PLANS,
    N_SUBSYSTEMS,
    N_VERBS,
    PureCivFormer,
    export_cvfc_binary,
    hl_gauss_loss,
)
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    DEFAULT_GAE_LAMBDA,
    DEFAULT_GAMMA_TURN,
    compute_clipped_is_ratio,
    compute_decision_level_turn_gae,
)

SUB_RESEARCH = 0
SUB_CITY_PRODUCTION = 1
SUB_POLICY_CIVICS = 6
SUB_UNIT_ORDER = 11

V_WIN_MIN = float(real_rl.DEFAULT_RL_V_WIN_MIN)  # -1.5
V_WIN_MAX = float(real_rl.DEFAULT_RL_V_WIN_MAX)  # 3.8


def _pack_rel_2bit_np(rel_mat: np.ndarray) -> np.ndarray:
    flat = np.asarray(rel_mat, dtype=np.uint8).reshape(-1) & 0x03
    n_bytes = (flat.size + 3) // 4
    padded = np.zeros(n_bytes * 4, dtype=np.uint8)
    padded[: flat.size] = flat
    return (
        padded[0::4]
        | (padded[1::4] << 2)
        | (padded[2::4] << 4)
        | (padded[3::4] << 6)
    ).astype(np.uint8, copy=False)


def _build_deterministic_varlen_batch(seed: int = 20261210) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build a 36-row deterministic VarLen batch (3 episodes x 3 turns, mixed L in {64, 96}).

    Row distribution (36 total):
      - 24 x SUB_UNIT_ORDER (66.7%)
      -  4 x SUB_CITY_PRODUCTION (11.1%)
      -  4 x SUB_RESEARCH (11.1%)
      -  4 x SUB_POLICY_CIVICS (11.1%)
    Behavior temperatures rotate across {0.15, 0.25, 0.35} by episode.
    """
    rng = np.random.default_rng(seed)
    temps = (0.15, 0.25, 0.35)
    # Per-episode turn layouts (12 decisions/episode, 36 total):
    #   Turn 0: SUB_RESEARCH + SUB_CITY_PRODUCTION + SUB_POLICY_CIVICS + 1 SUB_UNIT_ORDER
    #   Turn 1: SUB_CITY_PRODUCTION (ep 0) / SUB_RESEARCH (ep 1) / SUB_POLICY_CIVICS (ep 2) + 3 SUB_UNIT_ORDER
    #   Turn 2: 4 SUB_UNIT_ORDER
    extra_strat_by_ep = (SUB_CITY_PRODUCTION, SUB_RESEARCH, SUB_POLICY_CIVICS)

    samples: List[Dict[str, Any]] = []
    K = 8

    for ep_i in range(3):
        ep_id = 1001 + ep_i
        bt = float(temps[ep_i])
        ep_ret_base = -0.75 if ep_i == 0 else (0.45 if ep_i == 1 else 2.65)
        cap_lbl = 1.0 if ep_i == 0 else 0.0

        for trn_idx in range(3):
            turn = 40 + trn_idx * 25
            l_w = 64 if (ep_i + trn_idx) % 2 == 0 else 96
            n_active = l_w - 6

            wf = rng.normal(0.0, 0.4, size=(l_w, D_WORLD_IN)).astype(np.float16)
            wf[0, 0] = np.float16(turn / 330.0)
            wf[0, 15] = np.float16(0.5 if ep_i == 0 else 0.0)  # war signal for plan aux
            wt = rng.integers(3, 10, size=(l_w,), dtype=np.uint8)
            wt[0], wt[1], wt[2] = 0, 1, 2
            wm = np.zeros((l_w,), dtype=np.bool_)
            wm[:n_active] = True
            wqr = np.full((l_w, 2), -1, dtype=np.int16)
            wqr[3:n_active] = rng.integers(0, 40, size=(n_active - 3, 2), dtype=np.int16)
            rel_mat = rng.integers(0, 4, size=(l_w, l_w), dtype=np.uint8)
            rel_mat[n_active:, :] = 3
            rel_mat[:, n_active:] = 3
            wrel_p = _pack_rel_2bit_np(rel_mat)
            mem_prev = rng.normal(0.0, 0.15, size=(D_MEM,)).astype(np.float16)
            plan_probs = rng.dirichlet(np.ones(N_PLANS)).astype(np.float16)

            w_dict: Dict[str, Any] = {
                "world_len": l_w,
                "world_feat": wf,
                "world_type": wt,
                "world_mask": wm,
                "world_hex_qr": wqr,
                "world_rel_packed": wrel_p,
                "mem_prev": mem_prev,
                "plan_probs": plan_probs,
                "map_w": 66,
            }

            if trn_idx == 0:
                sids = [SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_POLICY_CIVICS, SUB_UNIT_ORDER]
            elif trn_idx == 1:
                sids = [extra_strat_by_ep[ep_i], SUB_UNIT_ORDER, SUB_UNIT_ORDER, SUB_UNIT_ORDER]
            else:
                sids = [SUB_UNIT_ORDER, SUB_UNIT_ORDER, SUB_UNIT_ORDER, SUB_UNIT_ORDER]

            for d_i, sid in enumerate(sids):
                k = int(rng.integers(4, K + 1))
                c_feat = rng.normal(0.0, 0.35, size=(k, D_CAND_IN)).astype(np.float16)
                c_verb = rng.integers(0, N_VERBS, size=(k,), dtype=np.uint8)
                c_ptr = rng.integers(-1, n_active, size=(k,), dtype=np.int16)
                if l_w == 96:
                    c_ptr[0] = np.int16(n_active - 1)  # Exercise slot >= 64 in VarLen L=96
                c_rel = rng.integers(-6, 7, size=(k, 2), dtype=np.int16)
                chosen = int(rng.integers(0, k))
                is_last_in_ep = (trn_idx == 2) and (d_i == len(sids) - 1)
                turn_rew = float((ep_ret_base / 3.0) if d_i == 0 else 0.0)
                ret_val = float(ep_ret_base + 0.08 * trn_idx)

                samples.append(
                    {
                        "w": w_dict,
                        "sub_id": int(sid),
                        "turn": int(turn),
                        "seed": int(900001 + ep_i),
                        "diff_id": int(ep_i % 2),
                        "episode_id": int(ep_id),
                        "act_feat": rng.normal(0.0, 0.35, size=(D_ACT_IN,)).astype(np.float16),
                        "act_qr": rng.integers(0, 40, size=(2,), dtype=np.int16),
                        "k": k,
                        "cand_verb": c_verb,
                        "cand_ptr": c_ptr,
                        "cand_rel_qr": c_rel,
                        "cand_feat": c_feat,
                        "chosen_idx": chosen,
                        "old_logp": -1.25,  # overwritten with exact model behavior logp below when needed
                        "ret": ret_val,
                        "turn_reward": turn_rew,
                        "done": bool(is_last_in_ep),
                        "behavior_temp": bt,
                        "cap_risk_20t_label": cap_lbl,
                        "cap_risk_20t_valid": True,
                    }
                )

    # Pack into in-memory torch tensors matching fc_real_bnw_rl.cmd_train layout
    l_max = 96
    N = len(samples)
    rel_bytes = (l_max * l_max + 3) // 4
    wf_arr = np.zeros((N, l_max, D_WORLD_IN), dtype=np.float32)
    wt_arr = np.zeros((N, l_max), dtype=np.int64)
    wm_arr = np.zeros((N, l_max), dtype=np.bool_)
    wqr_arr = np.full((N, l_max, 2), -1, dtype=np.int64)
    wrel_p_arr = np.zeros((N, rel_bytes), dtype=np.uint8)
    wlen_arr = np.zeros((N,), dtype=np.int64)
    mp_arr = np.zeros((N, D_MEM), dtype=np.float32)
    af_arr = np.zeros((N, D_ACT_IN), dtype=np.float32)
    aqr_arr = np.zeros((N, 2), dtype=np.int64)
    sid_arr = np.zeros((N,), dtype=np.int64)
    cf_arr = np.zeros((N, K, D_CAND_IN), dtype=np.float32)
    cv_arr = np.zeros((N, K), dtype=np.int64)
    cp_arr = np.full((N, K), -1, dtype=np.int64)
    cr_arr = np.zeros((N, K, 2), dtype=np.int64)
    cm_arr = np.zeros((N, K), dtype=np.bool_)
    act_arr = np.zeros((N,), dtype=np.int64)
    ret_arr = np.zeros((N,), dtype=np.float32)
    trew_arr = np.zeros((N,), dtype=np.float32)
    done_arr = np.zeros((N,), dtype=np.bool_)
    ep_arr = np.zeros((N,), dtype=np.int64)
    turn_arr = np.zeros((N,), dtype=np.int64)
    bt_arr = np.zeros((N,), dtype=np.float32)
    cap_lbl_arr = np.zeros((N,), dtype=np.float32)
    cap_val_arr = np.zeros((N,), dtype=np.bool_)

    for i, s in enumerate(samples):
        w = s["w"]
        li = int(w["world_len"])
        wlen_arr[i] = li
        wf_arr[i, :li] = w["world_feat"].astype(np.float32)
        wt_arr[i, :li] = w["world_type"]
        wm_arr[i, :li] = w["world_mask"]
        wqr_arr[i, :li] = w["world_hex_qr"]
        wrel_p_arr[i] = (
            w["world_rel_packed"]
            if li == l_max
            else real_rl._pad_rel_packed_2bit(w["world_rel_packed"], li, l_max)
        )
        mp_arr[i] = w["mem_prev"].astype(np.float32)
        af_arr[i] = s["act_feat"].astype(np.float32)
        aqr_arr[i] = s["act_qr"]
        sid_arr[i] = s["sub_id"]
        ki = int(s["k"])
        cf_arr[i, :ki] = s["cand_feat"].astype(np.float32)
        cv_arr[i, :ki] = s["cand_verb"]
        cp_arr[i, :ki] = s["cand_ptr"]
        cr_arr[i, :ki] = s["cand_rel_qr"]
        cm_arr[i, :ki] = True
        act_arr[i] = s["chosen_idx"]
        ret_arr[i] = s["ret"]
        trew_arr[i] = s["turn_reward"]
        done_arr[i] = s["done"]
        ep_arr[i] = s["episode_id"]
        turn_arr[i] = s["turn"]
        bt_arr[i] = s["behavior_temp"]
        cap_lbl_arr[i] = s["cap_risk_20t_label"]
        cap_val_arr[i] = s["cap_risk_20t_valid"]

    tensors: Dict[str, Any] = {
        "N": N,
        "L_stored": l_max,
        "K": K,
        "wf": torch.from_numpy(wf_arr),
        "wt": torch.from_numpy(wt_arr),
        "wm": torch.from_numpy(wm_arr),
        "wqr": torch.from_numpy(wqr_arr),
        "wrel_p": torch.from_numpy(wrel_p_arr),
        "world_len": torch.from_numpy(wlen_arr),
        "mp": torch.from_numpy(mp_arr),
        "af": torch.from_numpy(af_arr),
        "aqr": torch.from_numpy(aqr_arr),
        "sid": torch.from_numpy(sid_arr),
        "cf": torch.from_numpy(cf_arr),
        "cv": torch.from_numpy(cv_arr),
        "cp": torch.from_numpy(cp_arr),
        "cr": torch.from_numpy(cr_arr),
        "cm": torch.from_numpy(cm_arr),
        "act": torch.from_numpy(act_arr),
        "ret": torch.from_numpy(ret_arr),
        "turn_reward": torch.from_numpy(trew_arr),
        "done": torch.from_numpy(done_arr),
        "episode_id": ep_arr,
        "turn": turn_arr,
        "behavior_temp": torch.from_numpy(bt_arr),
        "cap_risk_label": torch.from_numpy(cap_lbl_arr),
        "cap_risk_valid": torch.from_numpy(cap_val_arr),
        "map_w": 66,
    }
    return samples, tensors


def _forward_production_varlen(
    model: PureCivFormer,
    batch: Dict[str, Any],
    *,
    include_cap_risk: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """Run actual production VarLen unpack + `PureCivFormer.encode_world` + `score_actions` + `compute_critic_and_aux`."""
    l_mb = int(batch["L_stored"])
    wrel = real_rl._unpack_rel_2bit_varlen_gpu(batch["wrel_p"], l_src=l_mb, l_trim=l_mb)
    H_w, mem_n, _ = model.encode_world(
        batch["wf"],
        batch["wt"],
        batch["wm"],
        batch["wqr"],
        world_rel=wrel,
        mem_prev=batch["mp"],
        map_w=batch["map_w"],
        use_sdpa=True,
    )
    plan_logits = getattr(model, "_last_plan_logits")
    logits = model.score_actions(
        H_w,
        batch["wm"],
        batch["wqr"],
        batch["af"],
        batch["aqr"],
        batch["sid"],
        batch["cf"],
        batch["cv"],
        batch["cp"],
        batch["cr"],
        batch["cm"],
        map_w=batch["map_w"],
        use_sdpa=True,
    )
    cr_out = model.compute_critic_and_aux(
        H_w,
        batch["wm"],
        mem_n,
        grad_scale_factor=real_rl.DEFAULT_RL_CRITIC_GRAD_SCALE,
        rl_critic_only=True,
        include_cap_risk=include_cap_risk,
        world_summary=getattr(model, "_last_pma_summary", None),
    )
    return logits, cr_out, plan_logits


# ---------------------------------------------------------------------------
# 1. Production PPO Loss Gradient vs FP64 Finite Difference & Temp Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho_bar", [None, 1.2])
def test_production_ppo_loss_grad_matches_fp64_finite_diff_and_temp_invariance(
    rho_bar: float | None,
) -> None:
    """Autograd of production PPO loss wrt `PureCivFormer` logits matches FP64 central FD (<1e-4) and is T-invariant."""
    torch.manual_seed(77)
    _, batch = _build_deterministic_varlen_batch(seed=20261210)
    model = PureCivFormer()
    model.training_heads.configure_v_win_range(V_WIN_MIN, V_WIN_MAX)
    model.eval()

    with torch.no_grad():
        raw_logits, cr_out, _ = _forward_production_varlen(model, batch, include_cap_risk=False)

    cm = batch["cm"]
    act = batch["act"]
    sid = batch["sid"]
    bt = batch["behavior_temp"]
    clip_eps = 0.15

    # Compute exact production GAE advantages & sub_pg_weights on this VarLen batch
    gae_adv, _ = compute_decision_level_turn_gae(
        batch["turn_reward"],
        cr_out["v_win"].detach().float(),
        torch.from_numpy(batch["turn"]),
        batch["done"],
        episode_ids=batch["episode_id"],
        gamma=DEFAULT_GAMMA_TURN,
        lam=DEFAULT_GAE_LAMBDA,
        normalize=False,
    )
    adv_eff = ((gae_adv - gae_adv.mean()) / gae_adv.std().clamp(min=1e-4)).to(torch.float64)
    sub_pg_weights = real_rl.compute_sub_pg_weights(sid, n_subsystems=N_SUBSYSTEMS)
    w_pg = sub_pg_weights[sid.long()].to(torch.float64)

    # Small off-policy shift so ratio != 1.0 yet stays smoothly inside unclipped region
    gen = torch.Generator().manual_seed(123)
    lg_cur_f64 = raw_logits.detach().to(torch.float64)
    lg_old_f64 = lg_cur_f64 - 0.005 * torch.randn(lg_cur_f64.shape, generator=gen, dtype=torch.float64)
    bt_f64 = bt.to(torch.float64)
    old_lp_f64 = F.log_softmax((lg_old_f64 / bt_f64.unsqueeze(-1)).masked_fill(~cm, -1e9), dim=-1).gather(
        1, act.unsqueeze(1)
    ).squeeze(1).detach()

    # Independent pure-PyTorch FP64 PPO objective (zero shared trainer helpers -> true differential oracle)
    def _ref_ppo_loss_f64(lg_in: torch.Tensor) -> torch.Tensor:
        t_col = bt_f64.clamp(min=1e-3).unsqueeze(-1)
        lp_beh = F.log_softmax((lg_in / t_col).masked_fill(~cm, -1e9), dim=-1).gather(
            1, act.unsqueeze(1)
        ).squeeze(1)
        log_ratio = (lp_beh - old_lp_f64).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        if rho_bar is not None and float(rho_bar) > 0.0:
            rho_f = float(rho_bar)
            r_hi = min(1.0 + clip_eps, rho_f)
            r_lo = min(1.0 - clip_eps, r_hi)
            vtrace_rho = ratio.detach().clamp(max=rho_f)
            vt_scale = (vtrace_rho / ratio.detach().clamp(min=1e-8)).detach()
            r_clip = ratio.clamp(r_lo, r_hi).detach()
            use_unclipped = torch.where(adv_eff >= 0.0, ratio <= r_hi, ratio >= r_lo)
            pg_row = -torch.where(use_unclipped, (vt_scale * ratio) * adv_eff, r_clip * adv_eff)
        else:
            r_clip = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
            pg_row = -torch.minimum(ratio * adv_eff, r_clip * adv_eff)
        pg_row = pg_row * bt_f64.clamp(min=1e-3)
        return (pg_row * w_pg).mean()

    # Actual production FP32 autograd path: compute_behavior_log_probs -> compute_clipped_is_ratio -> compute_ppo_pg_row
    lg_prod = raw_logits.detach().float().clone().requires_grad_(True)
    new_lp_beh_prod = real_rl.compute_behavior_log_probs(lg_prod, cm, act, bt)
    is_prod = compute_clipped_is_ratio(
        new_lp_beh_prod, old_lp_f64.float(), clip_eps=clip_eps, rho_bar=rho_bar
    )
    pg_row_prod = real_rl.compute_ppo_pg_row(
        is_prod["ratio"],
        is_prod["clipped_ratio"],
        is_prod["vtrace_rho"],
        adv_eff.float(),
        clip_eps=clip_eps,
        rho_bar=rho_bar,
        behavior_temp=bt,
    )
    loss_prod = (pg_row_prod * w_pg.float()).mean()
    loss_prod.backward()
    grad_prod_f32 = lg_prod.grad.detach().to(torch.float64)

    # Independent FP64 central finite difference across EVERY row & valid candidate in the 36x8 batch
    eps = 1e-6
    grad_fd = torch.zeros_like(lg_cur_f64)
    n_rows, k_cols = lg_cur_f64.shape
    for i in range(n_rows):
        for j in range(k_cols):
            if not bool(cm[i, j].item()):
                continue
            lg_plus = lg_cur_f64.clone()
            lg_plus[i, j] += eps
            lg_minus = lg_cur_f64.clone()
            lg_minus[i, j] -= eps
            grad_fd[i, j] = (_ref_ppo_loss_f64(lg_plus) - _ref_ppo_loss_f64(lg_minus)) / (2.0 * eps)

    max_err = float((grad_prod_f32 - grad_fd).abs().max().item())
    assert max_err < 1e-4, f"Production PPO logit grad vs FP64 FD mismatch (rho_bar={rho_bar}): max_err={max_err:.3e}"

    # Verify strict temperature-invariance of effective PG magnitude at T=0.15 vs T=0.35
    # on real PureCivFormer logits (matched behavior policy p_T = softmax(lg_T / T) at ratio=1)
    norms_by_temp: Dict[float, float] = {}
    unscaled_norms: Dict[float, float] = {}
    for temp_val in (0.15, 0.25, 0.35):
        bt_const = torch.full((n_rows,), float(temp_val), dtype=torch.float32)
        lg_t = (raw_logits.detach().float() * float(temp_val)).clone().requires_grad_(True)
        lp_t = real_rl.compute_behavior_log_probs(lg_t, cm, act, bt_const)
        is_t = compute_clipped_is_ratio(lp_t, lp_t.detach(), clip_eps=clip_eps, rho_bar=rho_bar)
        pg_t = real_rl.compute_ppo_pg_row(
            is_t["ratio"],
            is_t["clipped_ratio"],
            is_t["vtrace_rho"],
            adv_eff.float(),
            clip_eps=clip_eps,
            rho_bar=rho_bar,
            behavior_temp=bt_const,
        )
        ((pg_t * w_pg.float()).mean()).backward()
        norms_by_temp[temp_val] = float(lg_t.grad.detach().norm().item())

        # Negative control without behavior_temp scaling
        lg_u = (raw_logits.detach().float() * float(temp_val)).clone().requires_grad_(True)
        lp_u = real_rl.compute_behavior_log_probs(lg_u, cm, act, bt_const)
        is_u = compute_clipped_is_ratio(lp_u, lp_u.detach(), clip_eps=clip_eps, rho_bar=rho_bar)
        pg_u = real_rl.compute_ppo_pg_row(
            is_u["ratio"],
            is_u["clipped_ratio"],
            is_u["vtrace_rho"],
            adv_eff.float(),
            clip_eps=clip_eps,
            rho_bar=rho_bar,
            behavior_temp=None,
        )
        ((pg_u * w_pg.float()).mean()).backward()
        unscaled_norms[temp_val] = float(lg_u.grad.detach().norm().item())

    ratio_015_to_035 = norms_by_temp[0.15] / max(norms_by_temp[0.35], 1e-12)
    assert ratio_015_to_035 == pytest.approx(1.0, rel=1e-4), (
        f"Effective PG magnitude not T-invariant (T=0.15 vs T=0.35): ratio={ratio_015_to_035:.6f}"
    )
    unscaled_ratio = unscaled_norms[0.15] / max(unscaled_norms[0.35], 1e-12)
    assert unscaled_ratio == pytest.approx(0.35 / 0.15, rel=1e-4)


# ---------------------------------------------------------------------------
# 2. One Real Production Optimizer Step: Policy/Critic/Aux Updates & Grads
# ---------------------------------------------------------------------------


def test_production_optimizer_step_updates_policy_critic_aux_and_preserves_strategic_heads() -> None:
    """1 real production optimizer step cleanly updates policy/critic/aux, protects strategic heads & v_win bounds."""
    torch.manual_seed(99)
    _, batch = _build_deterministic_varlen_batch(seed=20261210)

    model = PureCivFormer()
    model.use_sdpa = True
    model.training_heads.configure_v_win_range(V_WIN_MIN, V_WIN_MAX)
    model.train()

    # Use actual production optimizer builder (production default base_lr=2e-5 -> critic_lr=6e-5)
    param_groups, trainable, lr_info = real_rl.build_ppo_optimizer_param_groups(
        model, base_lr=2e-5, bptt_len=1
    )
    assert lr_info["actor_lr"] == pytest.approx(2e-5)
    assert 3e-5 <= lr_info["critic_lr"] <= 8e-5
    opt = torch.optim.AdamW(param_groups)

    # Snapshot initial policy, critic, and aux parameters before step
    snap_policy = model.logit_out.weight.detach().clone()
    snap_sub_emb = model.sub_emb.weight.detach().clone()
    snap_critic = model.training_heads.v_win_head.weight.detach().clone()
    snap_cap_aux = model.training_heads.cap_risk_20t_head.weight.detach().clone()
    snap_plan_aux = model.plan_fc2.weight.detach().clone()

    # Pre-step forward to get old behavior logp & old_val
    with torch.no_grad():
        lg_old, cr_old, _ = _forward_production_varlen(model, batch, include_cap_risk=True)
        old_lp = real_rl.compute_behavior_log_probs(lg_old, batch["cm"], batch["act"], batch["behavior_temp"])
        old_val = cr_old["v_win"].float()
        assert bool(torch.all(torch.isfinite(old_val)))
        assert float(old_val.min().item()) >= V_WIN_MIN - 1e-5
        assert float(old_val.max().item()) <= V_WIN_MAX + 1e-5

    # Production turn-level GAE, sub_pg_weights, turn_inv_w, and grouped plan aux targets
    gae_adv, _ = compute_decision_level_turn_gae(
        batch["turn_reward"],
        old_val,
        torch.from_numpy(batch["turn"]),
        batch["done"],
        episode_ids=batch["episode_id"],
        gamma=DEFAULT_GAMMA_TURN,
        lam=DEFAULT_GAE_LAMBDA,
        normalize=False,
    )
    adv_norm = (gae_adv - gae_adv.mean()) / gae_adv.std().clamp(min=1e-4)
    sub_pg_weights = real_rl.compute_sub_pg_weights(batch["sid"], n_subsystems=N_SUBSYSTEMS)
    turn_inv_w = torch.from_numpy(
        real_rl.compute_turn_inverse_decision_weights(batch["episode_id"], batch["turn"], n_samples=batch["N"])
    ).float()
    plan_q = torch.from_numpy(
        real_rl.resolve_plan_regime_soft_targets(
            batch["wf"].numpy(),
            cap_risk_label=batch["cap_risk_label"].numpy(),
            cap_risk_valid=batch["cap_risk_valid"].numpy(),
        )
    )

    # Single real production optimizer step
    opt.zero_grad(set_to_none=True)
    lg, cr_out, plan_logits = _forward_production_varlen(model, batch, include_cap_risk=True)
    lg_f = lg.float()
    lp_all = F.log_softmax(lg_f.masked_fill(~batch["cm"], -1e9), dim=-1)
    probs = lp_all.exp()
    ent = -torch.where(batch["cm"], probs * lp_all, torch.zeros_like(probs)).sum(dim=-1).mean()
    new_lp_beh = real_rl.compute_behavior_log_probs(lg_f, batch["cm"], batch["act"], batch["behavior_temp"])
    is_out = compute_clipped_is_ratio(new_lp_beh, old_lp, clip_eps=0.15, rho_bar=1.2)
    pg_row = real_rl.compute_ppo_pg_row(
        is_out["ratio"],
        is_out["clipped_ratio"],
        is_out["vtrace_rho"],
        adv_norm,
        clip_eps=0.15,
        rho_bar=1.2,
        behavior_temp=batch["behavior_temp"],
    )
    w_pg = sub_pg_weights[batch["sid"].long()]
    pg_loss = (pg_row * w_pg).mean()

    v_mask = turn_inv_w / turn_inv_w.mean().clamp(min=1e-8)
    v_loss = hl_gauss_loss(
        cr_out["v_win_logits"].float(),
        batch["ret"].clamp(V_WIN_MIN, V_WIN_MAX),
        model.training_heads.win_supports,
        model.training_heads.win_sigma,
        mask=v_mask,
    )
    cap_loss = real_rl.compute_masked_cap_risk_bce_loss(
        cr_out["cap_risk_20t_logit"].float(),
        batch["cap_risk_label"],
        batch["cap_risk_valid"],
        sample_weights=turn_inv_w,
    )
    plan_loss, _, _, _ = real_rl.compute_grouped_plan_aux_loss(plan_logits, plan_q)

    total_loss = pg_loss + 0.5 * v_loss - 0.005 * ent + 0.1 * cap_loss + 0.08 * plan_loss
    assert bool(torch.isfinite(total_loss).item())
    total_loss.backward()

    # Check ALL gradients are finite and measure per-head / per-subsystem gradient norms
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert bool(torch.all(torch.isfinite(p.grad)).item()), f"Non-finite grad in {name}"

    head_gn = real_rl.compute_per_head_grad_norms(model, n_subsystems=N_SUBSYSTEMS)
    assert head_gn["actor_trunk"] > 0.0
    assert head_gn["action_head"] > 0.0
    assert head_gn["critic_head"] > 0.0

    # Strategic heads (SUB_RESEARCH=0, SUB_CITY_PRODUCTION=1) must NOT be starved despite 67% SUB_UNIT_ORDER
    sub_gn = head_gn["sub_grad_norm_by_sub"]
    active_subs = (SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_POLICY_CIVICS, SUB_UNIT_ORDER)
    total_sub_gn = sum(float(sub_gn[s]) for s in active_subs)
    assert total_sub_gn > 0.0
    research_share = float(sub_gn[SUB_RESEARCH]) / total_sub_gn
    prod_share = float(sub_gn[SUB_CITY_PRODUCTION]) / total_sub_gn
    assert research_share >= 0.08, f"SUB_RESEARCH starved: share={research_share:.4f}, sub_gn={sub_gn}"
    assert prod_share >= 0.08, f"SUB_CITY_PRODUCTION starved: share={prod_share:.4f}, sub_gn={sub_gn}"

    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()

    # Verify policy, critic, and BOTH aux heads updated cleanly with finite weights
    assert not torch.equal(model.logit_out.weight.detach(), snap_policy)
    assert not torch.equal(model.sub_emb.weight.detach(), snap_sub_emb)
    assert not torch.equal(model.training_heads.v_win_head.weight.detach(), snap_critic)
    assert not torch.equal(model.training_heads.cap_risk_20t_head.weight.detach(), snap_cap_aux)
    assert not torch.equal(model.plan_fc2.weight.detach(), snap_plan_aux)
    for name, p in model.named_parameters():
        assert bool(torch.all(torch.isfinite(p)).item()), f"Non-finite weight after step in {name}"

    # Verify post-step v_win HL-Gauss predictions remain strictly inside [-1.5, 3.8]
    with torch.no_grad():
        _, cr_after, _ = _forward_production_varlen(model, batch, include_cap_risk=True)
        v_after = cr_after["v_win"].float()
        assert bool(torch.all(torch.isfinite(v_after)).item())
        assert float(v_after.min().item()) >= V_WIN_MIN - 1e-5
        assert float(v_after.max().item()) <= V_WIN_MAX + 1e-5


# ---------------------------------------------------------------------------
# 3. Critic Sidecar Round-Trip & End-to-End `cmd_train` Support-Range Trigger
# ---------------------------------------------------------------------------


def test_critic_sidecar_roundtrip_and_cmd_train_triggers_oof_support_range_changed(
    tmp_path: Path,
) -> None:
    """`save_critic_sidecar`/`load_critic_sidecar` round-trips & `cmd_train` triggers `oof_2fold_support_range_changed`."""
    torch.manual_seed(314)
    samples, batch = _build_deterministic_varlen_batch(seed=20261210)

    # 1. Exact save_critic_sidecar + load_critic_sidecar round-trip at [-1.5, 3.8]
    model_a = PureCivFormer()
    model_a.training_heads.configure_v_win_range(V_WIN_MIN, V_WIN_MAX)
    with torch.no_grad():
        # Give critic heads distinct non-default weights to verify real state transfer
        model_a.training_heads.v_win_head.weight.add_(0.03)
        model_a.training_heads.cap_risk_20t_head.bias.fill_(0.25)
        lg_init, cr_a, _ = _forward_production_varlen(model_a, batch, include_cap_risk=True)
        beh_lp = real_rl.compute_behavior_log_probs(lg_init, batch["cm"], batch["act"], batch["behavior_temp"])
    for i, s in enumerate(samples):
        s["old_logp"] = float(beh_lp[i].item())

    sc_exact = tmp_path / "exact.cvfc.critic.pt"
    real_rl.save_critic_sidecar(model_a, sc_exact)

    model_b = PureCivFormer()
    model_b.training_heads.configure_v_win_range(V_WIN_MIN, V_WIN_MAX)
    info_exact = real_rl.load_critic_sidecar(
        model_b,
        sc_exact,
        requested_v_win_min=V_WIN_MIN,
        requested_v_win_max=V_WIN_MAX,
    )
    assert info_exact["loaded"] is True
    assert info_exact["range_preserved"] is False
    assert info_exact["cap_risk_head_loaded"] is True
    assert info_exact["v_win_min"] == pytest.approx(V_WIN_MIN)
    assert info_exact["v_win_max"] == pytest.approx(V_WIN_MAX)
    assert torch.allclose(
        model_a.training_heads.v_win_head.weight,
        model_b.training_heads.v_win_head.weight,
        atol=0.0,
    )
    assert torch.allclose(
        model_a.training_heads.cap_risk_20t_head.bias,
        model_b.training_heads.cap_risk_20t_head.bias,
        atol=0.0,
    )
    with torch.no_grad():
        # Copy inference weights to verify identical v_win outputs
        model_b.load_state_dict(model_a.state_dict())
        _, cr_b, _ = _forward_production_varlen(model_b, batch, include_cap_risk=True)
        assert torch.allclose(cr_a["v_win"], cr_b["v_win"], atol=1e-6)

    # 2. Narrower sidecar ([-1.0, 3.3]) loaded with [-1.5, 3.8] sets range_preserved=True
    init_cvfc = tmp_path / "init_model.cvfc"
    export_cvfc_binary(model_a, init_cvfc)

    model_narrow = PureCivFormer()
    model_narrow.training_heads.configure_v_win_range(-1.0, 3.3)
    narrow_sidecar = tmp_path / "narrow.critic.pt"
    real_rl.save_critic_sidecar(model_narrow, narrow_sidecar)

    model_check = PureCivFormer()
    model_check.training_heads.configure_v_win_range(V_WIN_MIN, V_WIN_MAX)
    info_narrow = real_rl.load_critic_sidecar(
        model_check,
        narrow_sidecar,
        requested_v_win_min=V_WIN_MIN,
        requested_v_win_max=V_WIN_MAX,
    )
    assert info_narrow["loaded"] is True
    assert info_narrow["range_preserved"] is True
    assert info_narrow["v_win_min"] == pytest.approx(V_WIN_MIN)
    assert info_narrow["v_win_max"] == pytest.approx(V_WIN_MAX)
    assert float(model_check.training_heads.win_supports[0].item()) == pytest.approx(V_WIN_MIN)
    assert float(model_check.training_heads.win_supports[-1].item()) == pytest.approx(V_WIN_MAX)

    # 3. End-to-end production `cmd_train` on packed VarLen NPZ:
    #    Pass A (narrow sidecar -> wider [-1.5, 3.8]) MUST trigger `oof_2fold_support_range_changed`!
    npz_path = tmp_path / "varlen_rl_batch.npz"
    real_rl.pack_rl_batch_npz(samples, npz_path)

    out_cvfc_a = tmp_path / "out_a.cvfc"
    metrics_a_p = tmp_path / "metrics_a.json"
    rc_a = real_rl.main(
        [
            "train",
            "--init-cvfc",
            str(init_cvfc),
            "--init-critic-sidecar",
            str(narrow_sidecar),
            "--rl-batch",
            str(npz_path),
            "--out-cvfc",
            str(out_cvfc_a),
            "--metrics-json",
            str(metrics_a_p),
            "--epochs",
            "1",
            "--minibatch-size",
            "36",
            "--lr",
            "1e-4",
            "--use-behavior-logp",
            "--cap-risk-aux-coef",
            "0.1",
            "--plan-aux-coef",
            "0.08",
            "--v-win-min",
            str(V_WIN_MIN),
            "--v-win-max",
            str(V_WIN_MAX),
            "--seed",
            "42",
        ]
    )
    assert rc_a == 0
    rep_a = json.loads(metrics_a_p.read_text(encoding="utf-8"))
    assert rep_a["critic_warmfit_mode"] == "oof_2fold_support_range_changed"
    assert rep_a["v_win_min"] == pytest.approx(V_WIN_MIN)
    assert rep_a["v_win_max"] == pytest.approx(V_WIN_MAX)
    assert rep_a["has_behavior_temp"] is True
    assert Path(rep_a["out_critic_sidecar"]).is_file()

    #    Pass B (matching [-1.5, 3.8] sidecar from Pass A) MUST take `skipped_sidecar_loaded`!
    out_cvfc_b = tmp_path / "out_b.cvfc"
    metrics_b_p = tmp_path / "metrics_b.json"
    rc_b = real_rl.main(
        [
            "train",
            "--init-cvfc",
            str(out_cvfc_a),
            "--init-critic-sidecar",
            str(rep_a["out_critic_sidecar"]),
            "--rl-batch",
            str(npz_path),
            "--out-cvfc",
            str(out_cvfc_b),
            "--metrics-json",
            str(metrics_b_p),
            "--epochs",
            "1",
            "--minibatch-size",
            "36",
            "--lr",
            "1e-4",
            "--use-behavior-logp",
            "--v-win-min",
            str(V_WIN_MIN),
            "--v-win-max",
            str(V_WIN_MAX),
            "--seed",
            "43",
        ]
    )
    assert rc_b == 0
    rep_b = json.loads(metrics_b_p.read_text(encoding="utf-8"))
    assert rep_b["critic_sidecar_loaded"] is True
    assert rep_b["critic_warmfit_mode"] == "skipped_sidecar_loaded"
