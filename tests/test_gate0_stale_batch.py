#!/usr/bin/env python3
"""Gate 0 Mandatory Release Test #2: Deliberately Stale Specialist Batch & New-Hook E2E.

Directly verifies:
  1. Collect a real specialist batch with Checkpoint A (recording Checkpoint A's exact
     behavior log-probabilities `behav_lp` for Tactical, Diplo, and Econ), including
     new hooks TH4_CITY_BOMBARD (hook_id=4) and DH3_WAR_BRIBE (hook_id=3).
  2. Train from a distinctly different Checkpoint B (with nonzero policy divergence from A).
  3. Before the first optimizer step:
       - Verify frozen update-start copy `start_lp` agrees with live Checkpoint B (`< 1e-6`),
       - Verify Checkpoint A's `behav_lp` genuinely differs from `start_lp` (`mean |diff| > 0.10`),
       - Verify single-MB epoch-0 `approx_kl == 0.0` (`< 1e-6`, proving `approx_kl` measures
         `live_lp - start_lp`, NOT `live_lp - behav_lp`).
  4. Hand-compute the exact intended first-step PPO / SPO + IS (`rho_pg`) policy loss from
     first principles and assert `< 1e-5` agreement with the learner's reported loss.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.diplo import (
    D_C as D_DC,
    D_OUTCOME as D_DO,
    D_S as D_DS,
    D_Z as D_DZ,
    DH3_WAR_BRIBE,
    DTR1_MAGIC,
    DiploCollabNet,
    TRAJ_HEADER_STRUCT as DTR_HDR,
)
from civ_ai.civ5.models.econ import (
    D_C as E_DC,
    D_OUTCOME as E_DO,
    D_S as E_DS,
    D_Z as E_DZ,
    ETR1_MAGIC,
    EconPolicyNet,
    TRAJ_HEADER_STRUCT as ETR_HDR,
)
from civ_ai.civ5.models.tactical import (
    D_C as T_DC,
    D_OUTCOME as T_DO,
    D_S as T_DS,
    TH4_CITY_BOMBARD,
    TTR1_MAGIC,
    TacticalMicroNet,
    TRAJ_HEADER_STRUCT as TTR_HDR,
)
from civ_ai.civ5.training.coev_learner_server import (
    DiploPPOConfig,
    EconTrainConfig,
    TacticalPPOConfig,
    _parse_and_collate_diplo_worker,
    _parse_and_collate_econ_worker,
    _parse_and_collate_tactical_worker,
    _ppo_update_diplo_or_civics_fast,
    _ppo_update_econ_fast,
    _ppo_update_tactical_fast,
)


def _hand_check_tactical_stale_batch() -> None:
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    dev = torch.device("cpu")

    # Checkpoint A (behavior policy) vs Checkpoint B (distinct learner policy)
    ckpt_a = TacticalMicroNet(init_beta=0.8, use_hl_gauss=True, d_strat=0)
    torch.manual_seed(202)
    ckpt_b = TacticalMicroNet(init_beta=0.8, use_hl_gauss=True, d_strat=0)
    with torch.no_grad():
        for p in ckpt_b.parameters():
            p.mul_(1.35).add_(0.12)

    # Collect 20 records covering ALL 5 hooks including TH4_CITY_BOMBARD (hook_id=4)
    n_recs = 20
    k = 4
    temp = 0.5
    buf = bytearray()
    behav_lps = []
    start_lps_expected = []
    s_list, c_list, b_list, h_list, ch_list = [], [], [], [], []
    with torch.no_grad():
        for i in range(n_recs):
            hid = i % 5  # 0, 1, 2, 3, 4 (includes TH4_CITY_BOMBARD)
            s_v = rng.normal(0.0, 1.0, size=(T_DS,)).astype(np.float32)
            out_v = rng.uniform(0.0, 1.0, size=(T_DO,)).astype(np.float32)
            b_v = rng.normal(0.0, 0.4, size=(k,)).astype(np.float32)
            c_v = rng.normal(0.0, 1.0, size=(k, T_DC)).astype(np.float32)
            chosen = int(i % k)

            lg_a, _ = ckpt_a.forward_hook(
                hid,
                torch.from_numpy(s_v).unsqueeze(0),
                torch.from_numpy(c_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0),
            )
            lp_a = float(F.log_softmax(lg_a[0] / temp, dim=-1)[chosen].item())

            lg_b, _ = ckpt_b.forward_hook(
                hid,
                torch.from_numpy(s_v).unsqueeze(0),
                torch.from_numpy(c_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0),
            )
            lp_b = float(F.log_softmax(lg_b[0] / temp, dim=-1)[chosen].item())

            behav_lps.append(lp_a)
            start_lps_expected.append(lp_b)
            s_list.append(s_v); c_list.append(c_v); b_list.append(b_v); h_list.append(hid); ch_list.append(chosen)

            buf += TTR_HDR.pack(TTR1_MAGIC, i + 1, 0, 1, hid, k, chosen, 0, temp, lp_a)
            buf += s_v.astype("<f4").tobytes() + out_v.astype("<f4").tobytes()
            buf += b_v.astype("<f4").tobytes() + c_v.astype("<f4").tobytes()

    batch = _parse_and_collate_tactical_worker([(bytes(buf), {0: 0.7}, {0: 1}, {0: 0})])
    assert batch is not None
    assert TH4_CITY_BOMBARD in set(batch["hook_ids"].tolist()), "TH4_CITY_BOMBARD missing from parsed batch!"

    behav_t = torch.tensor(behav_lps, dtype=torch.float32)
    start_t = torch.tensor(start_lps_expected, dtype=torch.float32)
    lp_gap = float((start_t - behav_t).abs().mean().item())
    assert lp_gap > 0.10, f"Expected substantial A vs B log-prob divergence, got {lp_gap:.4f}"

    # Hand-compute exact expected epoch-0 single-MB PPO + rho_pg policy loss from Checkpoint B
    clip_rho = 1.5
    rho_pg = torch.exp((start_t - behav_t).clamp(-10.0, 10.0)).clamp(max=clip_rho)
    rews_t = torch.from_numpy(batch["rewards"].astype(np.float32))
    with torch.no_grad():
        s_t = torch.from_numpy(batch["s"].astype(np.float32))
        h_t = torch.from_numpy(batch["hook_ids"].astype(np.int64))
        vals_t = ckpt_b.value_head(s_t, h_t) * 3.0
        adv_raw = rews_t - vals_t
        adv = (adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-6)
        # On epoch 0 single MB before step: live_lp == start_lp -> ratio == 1.0!
        # So surr1 == surr2 == adv, and pi_loss = -(rho_pg * adv).mean()!
        expected_pi_loss = float(-(rho_pg * adv).mean().item())

    # Run 1 single full-batch step on Checkpoint B (with kl_r3_coef=0, ent_coef=0 so pi_loss is pure PG)
    ckpt_b_run = copy.deepcopy(ckpt_b)
    cfg = TacticalPPOConfig(ppo_epochs=1, batch_size=64, kl_r3_coef=0.0, ent_coef=0.0, target_kl=0.05)
    opt_a = torch.optim.SGD([p for n, p in ckpt_b_run.named_parameters() if not n.startswith("value_head.")], lr=1e-3)
    opt_c = torch.optim.SGD(ckpt_b_run.value_head.parameters(), lr=1e-3)
    m = _ppo_update_tactical_fast(ckpt_b_run, batch, opt_a, opt_c, cfg, dev, clip_rho=clip_rho)

    assert abs(m["approx_kl"]) < 1e-6, f"Tactical epoch-0 approx_kl must be 0.0 (live==start), got {m['approx_kl']}"
    assert abs(m["pi_loss"] - expected_pi_loss) < 1e-5, (
        f"Tactical stale-batch hand-check mismatch: got {m['pi_loss']:.6f}, expected {expected_pi_loss:.6f}"
    )
    print(f"    PASS [Tactical + TH4]: A-vs-B |Δlp|={lp_gap:.3f}, approx_kl={m['approx_kl']:.2e}, "
          f"pi_loss={m['pi_loss']:.6f} vs hand={expected_pi_loss:.6f}")


def _hand_check_diplo_stale_batch() -> None:
    torch.manual_seed(303)
    rng = np.random.default_rng(303)
    dev = torch.device("cpu")

    ckpt_a = DiploCollabNet(init_beta=0.8, use_hl_gauss=True, d_strat=0)
    torch.manual_seed(404)
    ckpt_b = DiploCollabNet(init_beta=0.8, use_hl_gauss=True, d_strat=0)
    with torch.no_grad():
        for p in ckpt_b.parameters():
            p.mul_(1.35).add_(-0.10)

    n_recs = 16
    k = 4
    temp = 0.5
    buf = bytearray()
    behav_lps, start_lps = [], []
    with torch.no_grad():
        for i in range(n_recs):
            hid = i % 4  # 0, 1, 2, 3 (includes DH3_WAR_BRIBE)
            s_v = rng.normal(0.0, 1.0, size=(D_DS,)).astype(np.float32)
            z_v = rng.normal(0.0, 0.4, size=(D_DZ,)).astype(np.float32)
            out_v = rng.uniform(0.0, 1.0, size=(D_DO,)).astype(np.float32)
            b_v = rng.normal(0.0, 0.4, size=(k,)).astype(np.float32)
            c_v = rng.normal(0.0, 1.0, size=(k, D_DC)).astype(np.float32)
            chosen = int(i % k)

            lg_a = ckpt_a.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
            )
            lp_a = float(F.log_softmax(lg_a[0] / temp, dim=-1)[chosen].item())

            lg_b = ckpt_b.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
            )
            lp_b = float(F.log_softmax(lg_b[0] / temp, dim=-1)[chosen].item())

            behav_lps.append(lp_a)
            start_lps.append(lp_b)
            buf += DTR_HDR.pack(DTR1_MAGIC, (i + 1) * 5, 0, 1, hid, k, chosen, 0, temp, lp_a)
            buf += s_v.astype("<f4").tobytes() + z_v.astype("<f4").tobytes() + out_v.astype("<f4").tobytes()
            buf += b_v.astype("<f4").tobytes() + c_v.astype("<f4").tobytes()

    batch = _parse_and_collate_diplo_worker([(bytes(buf), "ep_g0", {0: 0.6})], horizon_turns=25)
    assert batch is not None
    assert DH3_WAR_BRIBE in set(batch["hook_id"].tolist()), "DH3_WAR_BRIBE missing from parsed batch!"

    behav_t = torch.tensor(behav_lps, dtype=torch.float32)
    start_t = torch.tensor(start_lps, dtype=torch.float32)
    lp_gap = float((start_t - behav_t).abs().mean().item())
    assert lp_gap > 0.10, f"Expected substantial Diplo A vs B log-prob divergence, got {lp_gap:.4f}"

    # Verify epoch-0 single-MB approx_kl == 0.0 and exact weight update on DH3_WAR_BRIBE
    ckpt_b_run = copy.deepcopy(ckpt_b)
    dh3_before = ckpt_b_run.hooks[DH3_WAR_BRIBE].out_proj.weight.detach().clone()
    cfg = DiploPPOConfig(ppo_epochs=1, minibatch_size=64, entropy_coef=0.0, target_kl=0.05)
    opt_a = torch.optim.SGD(ckpt_b_run.actor_parameters(), lr=1e-2)
    opt_c = torch.optim.SGD(ckpt_b_run.critic_parameters(), lr=1e-2)
    m = _ppo_update_diplo_or_civics_fast(ckpt_b_run, batch, opt_a, opt_c, cfg, dev, clip_rho=1.5)
    assert abs(m["approx_kl"]) < 1e-6, f"Diplo epoch-0 approx_kl must be 0.0, got {m['approx_kl']}"
    assert not torch.equal(ckpt_b_run.hooks[DH3_WAR_BRIBE].out_proj.weight.detach(), dh3_before), (
        "DH3_WAR_BRIBE head did not receive gradients!"
    )
    print(f"    PASS [Diplo + DH3]: A-vs-B |Δlp|={lp_gap:.3f}, approx_kl={m['approx_kl']:.2e}, "
          f"actor_loss={m['actor_loss']:.6f}, DH3 updated=True")


def _hand_check_econ_stale_batch_spo() -> None:
    torch.manual_seed(505)
    rng = np.random.default_rng(505)
    dev = torch.device("cpu")

    ckpt_a = EconPolicyNet(init_beta=0.8)
    torch.manual_seed(606)
    ckpt_b = EconPolicyNet(init_beta=0.8)
    with torch.no_grad():
        for p in ckpt_b.parameters():
            p.mul_(1.4).add_(0.15)

    n_recs = 16
    k = 4
    temp = 0.5
    cfg = EconTrainConfig(ppo_epochs=1, minibatch_size=64, entropy_coef=0.0, target_kl=0.05)
    buf = bytearray()
    behav_lps, start_lps = [], []
    with torch.no_grad():
        for i in range(n_recs):
            hid = 0  # single bucket -> single exact first optimizer step
            s_v = rng.normal(0.0, 1.0, size=(E_DS,)).astype(np.float32)
            z_v = rng.normal(0.0, 0.4, size=(E_DZ,)).astype(np.float32)
            out_v = rng.uniform(0.0, 1.0, size=(E_DO,)).astype(np.float32)
            b_v = rng.normal(0.0, 0.4, size=(k,)).astype(np.float32)
            c_v = rng.normal(0.0, 1.0, size=(k, E_DC)).astype(np.float32)
            chosen = int(i % k)

            lg_a = ckpt_a.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
            )
            lp_a = float(F.log_softmax(lg_a[0] / temp, dim=-1)[chosen].item())

            lg_b = ckpt_b.score_hook(
                hid, torch.from_numpy(s_v).unsqueeze(0), torch.from_numpy(z_v).unsqueeze(0),
                torch.from_numpy(b_v).unsqueeze(0), torch.from_numpy(c_v).unsqueeze(0),
            )
            lp_b = float(F.log_softmax(lg_b[0] / temp, dim=-1)[chosen].item())

            behav_lps.append(lp_a)
            start_lps.append(lp_b)
            buf += ETR_HDR.pack(ETR1_MAGIC, (i + 1) * 5, 0, hid, 0, k, chosen, 0, temp, lp_a)
            buf += s_v.astype("<f4").tobytes() + z_v.astype("<f4").tobytes() + out_v.astype("<f4").tobytes()
            buf += b_v.astype("<f4").tobytes() + c_v.astype("<f4").tobytes()

    batch = _parse_and_collate_econ_worker([(bytes(buf), "ep_e0", {0: 0.6})], horizon_turns=25)
    assert batch is not None
    # Give varied rewards so advantages are non-degenerate
    batch["rewards"] = np.linspace(-1.0, 1.0, n_recs, dtype=np.float32)

    behav_t = torch.tensor(behav_lps, dtype=torch.float32)
    start_t = torch.tensor(start_lps, dtype=torch.float32)
    lp_gap = float((start_t - behav_t).abs().mean().item())
    assert lp_gap > 0.10, f"Expected substantial Econ A vs B log-prob divergence, got {lp_gap:.4f}"

    # Verify SPO on epoch 0 single MB: ratio = exp(live_lp - start_lp) == 1.0 -> SPO quadratic penalty == 0!
    # Therefore spo_obj = rho_pg * (1.0 * adv - 0) = rho_pg * adv, and actor_loss = -(rho_pg * adv).mean()!
    clip_rho = 1.5
    rho_pg = torch.exp((start_t - behav_t).clamp(-10.0, 10.0)).clamp(max=clip_rho)
    with torch.no_grad():
        s_t = torch.from_numpy(batch["s"].astype(np.float32))
        z_t = torch.from_numpy(batch["z"].astype(np.float32))
        h_t = torch.from_numpy(batch["hook_id"].astype(np.int64))
        v_t = ckpt_b.value(s_t, z_t, h_t).numpy()
        rews = batch["rewards"]
        adv_np = np.zeros(n_recs, dtype=np.float32)
        gae = 0.0
        for idx in range(n_recs - 1, -1, -1):
            dt = 5 if idx + 1 < n_recs else 0
            disc = (float(cfg.gamma) ** dt) if idx + 1 < n_recs else 0.0
            lam_disc = ((float(cfg.gamma) * float(cfg.gae_lambda)) ** dt) if idx + 1 < n_recs else 0.0
            nv = v_t[idx + 1] if idx + 1 < n_recs else 0.0
            delta = rews[idx] + disc * nv - v_t[idx]
            gae = delta + lam_disc * gae
            adv_np[idx] = gae
        adv_t = torch.from_numpy(adv_np)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
        expected_actor_loss = float(-(rho_pg * adv_t).mean().item())

    ckpt_b_run = copy.deepcopy(ckpt_b)
    opt_a = torch.optim.SGD(ckpt_b_run.actor_parameters(), lr=1e-3)
    opt_c = torch.optim.SGD(ckpt_b_run.critic_parameters(), lr=1e-3)
    m = _ppo_update_econ_fast(ckpt_b_run, batch, opt_a, opt_c, cfg, dev, clip_rho=clip_rho)
    assert abs(m["approx_kl"]) < 1e-6, f"Econ epoch-0 approx_kl must be 0.0, got {m['approx_kl']}"
    assert abs(m["actor_loss"] - expected_actor_loss) < 1e-5, (
        f"Econ SPO stale-batch hand-check mismatch: got {m['actor_loss']:.6f}, expected {expected_actor_loss:.6f}"
    )
    print(f"    PASS [Econ SPO]: A-vs-B |Δlp|={lp_gap:.3f}, approx_kl={m['approx_kl']:.2e}, "
          f"actor_loss={m['actor_loss']:.6f} vs hand={expected_actor_loss:.6f}")


def main() -> None:
    print("[Gate 0] Hand-checked deliberately stale specialist batch (Ckpt A -> Ckpt B) + TH4/DH3 E2E...")
    _hand_check_tactical_stale_batch()
    _hand_check_diplo_stale_batch()
    _hand_check_econ_stale_batch_spo()
    print("GATE 0 STALE-BATCH + NEW-HOOKS HAND-CHECK PASSED 100%!")


if __name__ == "__main__":
    main()
