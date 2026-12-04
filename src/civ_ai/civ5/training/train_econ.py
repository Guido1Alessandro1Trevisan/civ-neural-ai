"""SPO / PPO + HL-Gauss Trainer for the Economic & Great Person Reranker (`policy_econ.cvnn`).

Trains on `ETR1` trajectory logs emitted by `CivEconPolicy.h` using Simple Policy
Optimization (SPO, Xie et al. 2024) or clipped PPO with GAE-lambda and a decoupled
HL-Gauss distributional critic (`EconValueHead`), then exports `policy_econ.cvnn`:
  - EH0_TRADE_ROUTE      (0): Rewards high-ROI trade routes, internal food/prod growth
      when expanding or at war, CS ally routes, and NOT feeding the #1 runaway leader.
  - EH1_GOLD_FAITH_ALLOC (1): Rewards urgent defensive hurries in sieged cities, high-ROI
      happiness/science hurries, and Industrial+ Faith Great Person timing matched to victory.
  - EH2_GREAT_PERSON     (2): Rewards early permanent tile improvements (Academy/Manufactory/
      Town/Holy Site) and late-game / wartime bulbing (`USE_POWER`, `CULTURE_BLAST`,
      `TOURISM_BLAST`, `GOLDEN_AGE`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .model_econ import (
        ALLOC_FAITH_GP,
        ALLOC_GOLD_HURRY,
        EH0_TRADE_ROUTE,
        EH1_GOLD_FAITH_ALLOC,
        EH2_GREAT_PERSON,
        EconPolicyNet,
        EconTrajRecord,
        load_econ_cvnn,
        load_etr1_records,
        save_econ_cvnn,
    )
except ImportError:
    from civ_ai.civ5.models.econ import (
        ALLOC_FAITH_GP,
        ALLOC_GOLD_HURRY,
        EH0_TRADE_ROUTE,
        EH1_GOLD_FAITH_ALLOC,
        EH2_GREAT_PERSON,
        EconPolicyNet,
        EconTrajRecord,
        load_econ_cvnn,
        load_etr1_records,
        save_econ_cvnn,
    )


@dataclass
class EconTrainConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    use_spo: bool = True
    use_hl_gauss: bool = True
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    ppo_epochs: int = 4
    minibatch_size: int = 64
    target_kl: float = 0.03
    horizon_turns: int = 25


def compute_econ_rewards(
    records: Sequence[EconTrajRecord],
    terminal_win_bonus: Optional[Dict[int, float]] = None,
    horizon_turns: int = 25,
) -> np.ndarray:
    """Compute per-step economic rewards combining medium-horizon empirical deltas + domain shaping.

    Outcome vector layout (CivEconPolicy.h):
      outcome[0]: own score / 1000
      outcome[1]: own score / leader_score
      outcome[2]: leader_score / mean_score
      outcome[3]: gold/turn / 100
      outcome[4]: science/turn / 100
      outcome[5]: culture/turn / 100
      outcome[6]: faith/turn / 80
      outcome[7]: excess happiness / 20
      outcome[8]: cities / 10
      outcome[9]: log1p(treasury) / 8
    """
    n = len(records)
    rewards = np.zeros(n, dtype=np.float32)
    if n == 0:
        return rewards

    by_ep_player: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_ep_player[(r.episode_id, r.player_id)].append(idx)

    for (_ep_id, pid), idxs in by_ep_player.items():
        idxs.sort(key=lambda i: records[i].turn)
        m = len(idxs)
        for pos, i in enumerate(idxs):
            rec = records[i]
            cur_out = rec.outcome
            chosen = int(np.clip(rec.chosen_idx, 0, rec.num_cands - 1))
            c = rec.cands[chosen]
            s = rec.s
            z = rec.z

            # 1. Medium-horizon empirical delta
            fut_idx = i
            target_turn = rec.turn + horizon_turns
            for j_pos in range(pos + 1, m):
                cand_i = idxs[j_pos]
                fut_idx = cand_i
                if records[cand_i].turn >= target_turn:
                    break
            fut_out = records[fut_idx].outcome

            d_rel_score = float(fut_out[1] - cur_out[1])
            d_runaway = float(cur_out[2] - fut_out[2])
            d_gold = float(fut_out[3] - cur_out[3])
            d_sci = float(fut_out[4] - cur_out[4])
            d_cult = float(fut_out[5] - cur_out[5])
            d_faith = float(fut_out[6] - cur_out[6])
            d_happy = float(fut_out[7] - cur_out[7])
            d_cities = float(fut_out[8] - cur_out[8])

            r_emp = (
                2.0 * d_rel_score
                + 0.4 * d_runaway
                + 0.35 * d_gold
                + 0.50 * d_sci
                + 0.35 * d_cult
                + 0.25 * d_faith
                + 0.25 * d_happy
                + 0.40 * d_cities
            )

            # 2. Economic domain shaping
            r_shape = 0.0
            if rec.hook_id == EH0_TRADE_ROUTE:
                is_intl = float(c[0]) > 0.5
                is_internal_fp = (float(c[1]) > 0.5) or (float(c[2]) > 0.5)
                feeds_runaway = float(c[13]) > 0.5
                at_war = float(s[13]) > 0.25
                gold_val = float(c[5])
                sci_val = float(c[6])
                fp_val = float(c[9]) + float(c[10])
                partner_rel = float(c[12])

                if feeds_runaway and is_intl:
                    r_shape -= 0.85  # Avoid enriching #1 runaway leader
                if is_internal_fp:
                    # Internal food/prod shines early/mid game and during wars (safe from plunder)
                    r_shape += (0.55 if at_war else 0.35) * min(fp_val, 2.0)
                if is_intl:
                    r_shape += 0.25 * min(gold_val, 2.0) + 0.35 * min(sci_val, 2.0) + 0.25 * partner_rel

            elif rec.hook_id == EH1_GOLD_FAITH_ALLOC:
                if rec.subtype == ALLOC_GOLD_HURRY:
                    is_sieged_city = float(c[8]) > 0.5
                    is_combat = float(c[2]) > 0.5
                    bldg_def = float(c[11])
                    happy_relief = float(c[12])
                    sci_cult = float(c[13])
                    emp_unhappy = float(s[11]) > 0.5

                    if is_sieged_city and (is_combat or bldg_def > 0.2):
                        r_shape += 0.90  # Emergency defense in sieged city
                    if emp_unhappy and happy_relief > 0.1:
                        r_shape += 0.55 * min(happy_relief, 1.5)
                    r_shape += 0.25 * min(sci_cult, 1.5)
                else:
                    # ALLOC_FAITH_GP
                    is_defer = float(c[0]) > 0.5
                    can_afford = float(c[10]) > 0.5
                    turns_norm = float(c[9])
                    is_sci_gp = float(c[1]) > 0.5
                    is_eng_gp = float(c[2]) > 0.5
                    is_cult_gp = float(c[4]) > 0.5
                    if not is_defer:
                        align = (
                            (1.0 + 2.0 * float(z[1])) * (0.45 if is_sci_gp else 0.0)
                            + (1.0 + 2.0 * float(z[6])) * (0.35 if is_eng_gp else 0.0)
                            + (1.0 + 2.0 * float(z[5])) * (0.35 if is_cult_gp else 0.0)
                        )
                        r_shape += align + (0.40 if can_afford else -0.35 * max(0.0, turns_norm - 0.7))
                    elif turns_norm > 1.0:
                        r_shape += 0.25

            elif rec.hook_id == EH2_GREAT_PERSON:
                is_use_power = float(c[0]) > 0.5
                is_tile_imp = float(c[1]) > 0.5
                is_burst = (
                    is_use_power
                    or float(c[2]) > 0.5
                    or float(c[3]) > 0.5
                    or float(c[4]) > 0.5
                )
                est_turns_left = float(c[12])  # turnsLeft / 200.0
                losing_war = float(c[14]) > 0.5

                if losing_war:
                    r_shape += 0.65 if is_burst else -0.65
                elif est_turns_left > 0.65:
                    # Early/mid game: permanent tile improvements (Academy/Manufactory/Town/Holy Site) compound
                    r_shape += 0.55 if is_tile_imp else 0.10
                elif est_turns_left < 0.35:
                    # Late game: instant bulb / culture blast / golden age / tourism blast dominates
                    r_shape += 0.65 if is_burst else -0.45

            rewards[i] = float(np.clip(r_emp + r_shape, -5.0, 5.0))

        if terminal_win_bonus and pid in terminal_win_bonus and m > 0:
            rewards[idxs[-1]] += float(terminal_win_bonus[pid])

    return rewards


def compute_gae_by_player(
    records: Sequence[EconTrajRecord],
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(records)
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)

    by_ep_player: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_ep_player[(r.episode_id, r.player_id)].append(idx)

    for idxs in by_ep_player.values():
        idxs.sort(key=lambda i: records[i].turn)
        gae = 0.0
        for pos in reversed(range(len(idxs))):
            i = idxs[pos]
            if pos + 1 < len(idxs):
                dt = max(0, int(records[idxs[pos + 1]].turn) - int(records[i].turn))
                disc = gamma ** dt
                next_v = float(values[idxs[pos + 1]])
                lam_disc = (gamma * gae_lambda) ** dt
            else:
                disc = 0.0
                next_v = 0.0
                lam_disc = 0.0
            delta = float(rewards[i]) + disc * next_v - float(values[i])
            gae = delta + lam_disc * gae
            advantages[i] = gae
            returns[i] = gae + float(values[i])

    adv_std = float(advantages.std())
    if adv_std > 1e-6:
        advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)
    return advantages, returns


def update_econ(
    model: EconPolicyNet,
    records: Sequence[EconTrajRecord],
    rewards: np.ndarray,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    cfg: EconTrainConfig = EconTrainConfig(),
    device: Optional[torch.device] = None,
    anchor: Optional[EconPolicyNet] = None,
    kl_coef: float = 0.0,
) -> Dict[str, float]:
    """Run one SPO/PPO + HL-Gauss update grouped by (hook_id, num_cands)."""
    if device is None:
        device = next(model.parameters()).device
    n = len(records)
    if n == 0:
        return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0}

    s_all = torch.tensor(np.stack([r.s for r in records]), dtype=torch.float32, device=device)
    z_all = torch.tensor(np.stack([r.z for r in records]), dtype=torch.float32, device=device)
    h_all = torch.tensor([r.hook_id for r in records], dtype=torch.long, device=device)
    old_lp_all = torch.tensor([r.log_prob for r in records], dtype=torch.float32, device=device)
    chosen_all = torch.tensor([r.chosen_idx for r in records], dtype=torch.long, device=device)
    temp_all = torch.tensor([max(1e-4, r.temp) for r in records], dtype=torch.float32, device=device)

    with torch.no_grad():
        values_np = model.value(s_all, z_all, h_all).cpu().numpy()

    adv_np, ret_np = compute_gae_by_player(records, rewards, values_np, cfg.gamma, cfg.gae_lambda)
    adv_all = torch.tensor(adv_np, dtype=torch.float32, device=device)
    ret_all = torch.tensor(ret_np, dtype=torch.float32, device=device)

    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        buckets[(r.hook_id, r.num_cands)].append(i)

    bucket_tensors: Dict[Tuple[int, int], Tuple[np.ndarray, torch.Tensor, torch.Tensor]] = {}
    for key, idxs in buckets.items():
        b_arr = np.stack([records[i].base_scores for i in idxs])
        c_arr = np.stack([records[i].cands for i in idxs])
        bucket_tensors[key] = (
            np.asarray(idxs, dtype=np.int64),
            torch.tensor(b_arr, dtype=torch.float32, device=device),
            torch.tensor(c_arr, dtype=torch.float32, device=device),
        )

    tot_actor_loss = 0.0
    tot_critic_loss = 0.0
    tot_ent = 0.0
    tot_kl = 0.0
    tot_kl_anchor = 0.0
    steps = 0

    rng = np.random.default_rng(42)

    for _epoch in range(cfg.ppo_epochs):
        epoch_kl = 0.0
        epoch_steps = 0

        for (hook_id, _num_cands), (idxs_np, b_t, c_t) in bucket_tensors.items():
            m = len(idxs_np)
            perm = rng.permutation(m)
            for start in range(0, m, cfg.minibatch_size):
                sub = perm[start : start + cfg.minibatch_size]
                g_idx = torch.tensor(idxs_np[sub], dtype=torch.long, device=device)
                sub_t = torch.tensor(sub, dtype=torch.long, device=device)

                s_mb = s_all[g_idx]
                z_mb = z_all[g_idx]
                h_mb = h_all[g_idx]
                b_mb = b_t[sub_t]
                c_mb = c_t[sub_t]
                act_mb = chosen_all[g_idx]
                old_lp_mb = old_lp_all[g_idx]
                adv_mb = adv_all[g_idx]
                ret_mb = ret_all[g_idx]
                temp_mb = temp_all[g_idx].unsqueeze(-1)

                logits = model.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb)
                scaled = logits / temp_mb
                log_probs = F.log_softmax(scaled, dim=-1)
                probs = log_probs.exp()
                new_lp = log_probs.gather(-1, act_mb.unsqueeze(-1)).squeeze(-1)
                entropy = -(probs * log_probs).sum(dim=-1).mean()

                log_ratio = (new_lp - old_lp_mb).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()

                if cfg.use_spo:
                    # Simple Policy Optimization (Xie et al., 2024): smooth quadratic trust-region penalty
                    spo_obj = ratio * adv_mb - (adv_mb.abs() / (2.0 * max(cfg.clip_eps, 1e-6))) * (ratio - 1.0).pow(2)
                    policy_loss = -spo_obj.mean()
                else:
                    surr1 = ratio * adv_mb
                    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                    policy_loss = -torch.min(surr1, surr2).mean()

                kl_anchor = torch.tensor(0.0, device=device)
                if anchor is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        anc_logits = anchor.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb)
                        anc_log_probs = F.log_softmax(anc_logits / temp_mb, dim=-1)
                    kl_anchor = (probs * (log_probs - anc_log_probs)).sum(dim=-1).mean()

                actor_loss = policy_loss - cfg.entropy_coef * entropy + float(kl_coef) * kl_anchor

                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor_parameters(), cfg.max_grad_norm)
                actor_opt.step()

                critic_loss = cfg.value_coef * model.value_head.loss(
                    s_mb, z_mb, h_mb, ret_mb, use_hl_gauss=cfg.use_hl_gauss
                )

                critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.critic_parameters(), cfg.max_grad_norm)
                critic_opt.step()

                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean().item()

                tot_actor_loss += float(actor_loss.item())
                tot_critic_loss += float(critic_loss.item())
                tot_ent += float(entropy.item())
                tot_kl += float(kl)
                tot_kl_anchor += float(kl_anchor.item())
                epoch_kl += float(kl)
                steps += 1
                epoch_steps += 1

        if epoch_steps > 0 and (epoch_kl / epoch_steps) > cfg.target_kl * 1.5:
            break

    denom = max(1, steps)
    return {
        "actor_loss": tot_actor_loss / denom,
        "critic_loss": tot_critic_loss / denom,
        "entropy": tot_ent / denom,
        "approx_kl": tot_kl / denom,
        "kl_anchor": tot_kl_anchor / denom,
        "mean_reward": float(rewards.mean()),
        "num_records": float(n),
    }


# Alias matching train_diplo.py / train_civics.py naming convention
ppo_update_econ = update_econ


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Economic & Great Person Reranker (policy_econ.cvnn)"
    )
    parser.add_argument("--logs", type=Path, required=True, help="Directory or file containing ETR1 .bin logs")
    parser.add_argument("--out", type=Path, required=True, help="Output policy_econ.cvnn path")
    parser.add_argument("--init", type=Path, default=None, help="Optional initial policy_econ.cvnn")
    parser.add_argument("--epochs", type=int, default=4, help="SPO/PPO epochs per batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--no-spo", action="store_true", help="Use clipped PPO instead of SPO")
    parser.add_argument("--no-hl-gauss", action="store_true", help="Use scalar MSE critic instead of HL-Gauss")
    args = parser.parse_args()

    model = load_econ_cvnn(args.init) if (args.init and args.init.exists()) else EconPolicyNet()
    log_files = [args.logs] if args.logs.is_file() else sorted(args.logs.glob("*.bin"))
    records: List[EconTrajRecord] = []
    for lf in log_files:
        records.extend(load_etr1_records(lf))
    if not records:
        raise SystemExit(f"No ETR1 records found under {args.logs}")

    cfg = EconTrainConfig(
        ppo_epochs=args.epochs,
        actor_lr=args.lr,
        use_spo=not args.no_spo,
        use_hl_gauss=not args.no_hl_gauss,
    )
    actor_opt = torch.optim.Adam(model.actor_parameters(), lr=cfg.actor_lr)
    critic_opt = torch.optim.Adam(model.critic_parameters(), lr=cfg.critic_lr)
    rewards = compute_econ_rewards(records, horizon_turns=cfg.horizon_turns)
    metrics = update_econ(model, records, rewards, actor_opt, critic_opt, cfg=cfg)
    save_econ_cvnn(model, args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes) | metrics={metrics}")


if __name__ == "__main__":
    main()
