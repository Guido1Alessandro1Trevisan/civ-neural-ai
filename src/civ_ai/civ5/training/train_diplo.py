"""PPO Trainer for the Diplomacy & Alliance Collaboration Reranker (`policy_diplo.cvnn`).

Teaches civs BOTH when TO collaborate AND when NOT to collaborate:
  - DH0_ALLY_PACT: Partner with trustworthy, complementary civs (high tech/gold ROI);
                   refuse runaway #1 leaders, untrustworthy backstabbers, and doomed/weak partners.
  - DH1_COOP_WAR : Join/propose coalitions with viable neighbors to gang up on a runaway/Deity leader;
                   refuse suicide wars or wars against weak targets that help a rival win.
  - DH2_DEAL_EVAL: Refuse feeding luxuries/strategic resources/gold to the #1 threat (harsh bucket);
                   make mutually beneficial trades with trustworthy allies (friendly/generous buckets).

Trains on `DTR1` trajectory logs emitted by `CivDiploPolicy.h` using clipped PPO with
GAE-lambda and a decoupled critic (`DiploValueHead`), then exports `policy_diplo.cvnn`.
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

from civ_ai.civ5.models.diplo import (
    D_C,
    D_OUTCOME,
    D_S,
    D_Z,
    DEAL_NUM_BUCKETS,
    DH0_ALLY_PACT,
    DH1_COOP_WAR,
    DH2_DEAL_EVAL,
    NUM_HOOKS,
    DiploCollabNet,
    DiploTrajRecord,
    load_diplo_cvnn,
    load_dtr1_records,
    save_diplo_cvnn,
)


@dataclass
class DiploPPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    critic_max_grad_norm: float = 0.5
    critic_huber_beta: float = 1.0
    ppo_epochs: int = 4
    minibatch_size: int = 64
    target_kl: float = 0.03
    horizon_turns: int = 25


def compute_diplo_rewards(
    records: Sequence[DiploTrajRecord],
    terminal_win_bonus: Optional[Dict[int, float]] = None,
    horizon_turns: int = 25,
) -> np.ndarray:
    """Compute per-step diplomacy rewards combining medium-horizon outcomes + collaboration shaping.

    Outcome vector layout (CivDiploPolicy.h):
      outcome[0]: own score / 1000
      outcome[1]: own score / leader_score (relative standing)
      outcome[2]: leader_score / mean_score (runaway dominance)
      outcome[3]: partner_score / leader_score
      outcome[4]: own science/turn / 100
      outcome[5]: own gold/turn / 100
      outcome[6]: coalition_war_against_leader_flag
      outcome[7]: backstab_penalty_flag
      outcome[8]: survival_health (cities / 10)
      outcome[9]: active pacts / 6

    Partner feature vector layout (cands[chosen_idx]):
      c[0]: target rank norm (0=#1 leader, 1=last)
      c[1]: target runaway ratio vs leader (1.0 = IS leader)
      c[2]: log(target_score / my_score)
      c[3]: log(target_mil / my_mil)
      c[4]: shared enemies / 3
      c[5]: border proximity (0..1)
      c[6]: trust (-1 backstabber .. +1 loyal)
      c[7]: DoF active, c[8]: DP active, c[9]: RA active
      c[10]: tech synergy, c[11]: gold synergy
      c[12]: partner active wars / 3
      c[13]: baseline diplo score
      c[14]: subtype / target_is_leader
      c[15]: candidate action encoding
    """
    n = len(records)
    rewards = np.zeros(n, dtype=np.float32)
    if n == 0:
        return rewards

    # Group indices by (episode_id, player_id) sorted by turn for medium-horizon outcome deltas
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

            # 1. Medium-horizon empirical delta (look ahead up to horizon_turns)
            fut_idx = i
            target_turn = rec.turn + horizon_turns
            for j_pos in range(pos + 1, m):
                cand_i = idxs[j_pos]
                fut_idx = cand_i
                if records[cand_i].turn >= target_turn:
                    break
            fut_out = records[fut_idx].outcome

            d_rel_score = float(fut_out[1] - cur_out[1])          # Catching up to leader
            d_runaway = float(cur_out[2] - fut_out[2])            # Positive if runaway leader slowed down
            d_sci = float(fut_out[4] - cur_out[4])                # Tech ROI
            d_gold = float(fut_out[5] - cur_out[5])               # Gold ROI
            d_surv = float(fut_out[8] - cur_out[8])               # Survival / city retention
            coalition_gain = float(fut_out[6]) * max(0.0, d_runaway)
            backstab_pen = -1.2 * max(0.0, float(fut_out[7] - cur_out[7]))

            r_emp = (
                2.0 * d_rel_score
                + 0.6 * d_runaway
                + 0.4 * d_sci
                + 0.25 * d_gold
                + 0.8 * d_surv
                + 0.8 * coalition_gain
                + backstab_pen
            )

            # 2. Strategic collaboration shaping (explicitly rewards BOTH good collab AND smart refusal,
            #    modulated by 10D personality z so Warmongers/Backstabbers and Diplo Brokers obey sliders)
            r_shape = 0.0
            z = rec.z
            diplo_affinity = float(
                np.clip(
                    0.5 + 1.5 * (float(z[4]) + float(z[9]) - 0.7 * float(z[0]) - 0.9 * float(z[6])),
                    0.15,
                    1.85,
                )
            )
            is_runaway_partner = (c[1] >= 0.92 and rec.s[14] < 0.5)  # Partner is #1 runaway and we are NOT #1
            is_untrustworthy = (c[6] < -0.3)
            is_doomed_weak = (c[2] < -0.7 and c[3] < -0.6)           # Far behind in score & military

            if rec.hook_id == DH0_ALLY_PACT:
                accepted = (chosen == 1)
                complementary = (c[6] >= 0.0) and (c[10] >= -0.3) and (not is_runaway_partner) and (not is_doomed_weak)
                if accepted:
                    if is_runaway_partner:
                        r_shape -= 0.9   # Do not prop up the #1 runaway leader
                    elif is_untrustworthy:
                        r_shape -= 1.0   # Do not ally with known backstabbers
                    elif is_doomed_weak:
                        r_shape -= 0.5   # Do not tie yourself to a doomed weak civ
                    elif complementary:
                        r_shape += diplo_affinity * (0.7 + 0.2 * float(np.clip(c[4], 0.0, 1.5)))  # Shared enemies bonus
                else:
                    # Reward smart refusals!
                    if is_runaway_partner or is_untrustworthy or is_doomed_weak:
                        r_shape += 0.65
                    elif complementary:
                        r_shape -= diplo_affinity * 0.45

            elif rec.hook_id == DH1_COOP_WAR:
                joined = (chosen == 1)
                target_is_leader = (c[14] >= 0.5 or c[1] >= 0.92)
                suicide_war = (c[3] > 0.9 and rec.s[11] >= 0.33)  # Target way stronger while already at war
                if joined:
                    if target_is_leader and not suicide_war:
                        r_shape += diplo_affinity * (1.0 + 0.25 * float(c[5]))  # Gang up on runaway leader!
                    elif suicide_war:
                        r_shape -= 1.1  # Suicide war penalty
                    elif not target_is_leader and rec.s[15] > 0.4:
                        r_shape -= 0.6  # Fighting a non-leader while a runaway exists helps the #1 win
                else:
                    if suicide_war or (not target_is_leader and rec.s[15] > 0.4):
                        r_shape += 0.65
                    elif target_is_leader and not suicide_war:
                        r_shape -= diplo_affinity * 0.55

            elif rec.hook_id == DH2_DEAL_EVAL:
                # Bucket 0=Harsh(-1.0), 1=Guarded(-0.5), 2=Base(0.0), 3=Friendly(+0.5), 4=Generous(+1.0)
                favor = float(c[15])
                is_ally = (c[7] > 0.5 or c[8] > 0.5) and (not is_runaway_partner) and (not is_untrustworthy)
                if is_runaway_partner:
                    # Penalize feeding #1 leader, reward harsh terms (favor < 0)
                    r_shape += -0.9 * favor
                elif is_untrustworthy:
                    r_shape += -0.6 * favor
                elif is_ally:
                    # Reward mutually beneficial trades with allies (favor > 0), scaled by diplo_affinity
                    r_shape += diplo_affinity * 0.75 * favor
                else:
                    # Neutral: mild preference for balanced trades, nudged harsher/friendlier by diplo_affinity
                    r_shape += (diplo_affinity - 1.0) * 0.20 * favor - 0.25 * abs(favor)

            rewards[i] = float(np.clip(r_emp + r_shape, -5.0, 5.0))

        # 3. Terminal game-level outcome bonus on last decision of player
        if terminal_win_bonus and pid in terminal_win_bonus and m > 0:
            rewards[idxs[-1]] += float(terminal_win_bonus[pid])

    return rewards


def compute_gae_by_player(
    records: Sequence[DiploTrajRecord],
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


def ppo_update_diplo(
    model: DiploCollabNet,
    records: Sequence[DiploTrajRecord],
    rewards: np.ndarray,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    cfg: DiploPPOConfig = DiploPPOConfig(),
    device: Optional[torch.device] = None,
    anchor: Optional[DiploCollabNet] = None,
    kl_coef: float = 0.03,
) -> Dict[str, float]:
    """Run one PPO update (multiple epochs over minibatches grouped by hook_id)."""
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

    # Group indices by (hook_id, num_cands) for clean vectorized scoring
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
                surr1 = ratio * adv_mb
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                kl_anchor = torch.tensor(0.0, device=device)
                if anchor is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        anc_logits = anchor.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb)
                        anc_log_probs = F.log_softmax(anc_logits / temp_mb, dim=-1)
                    kl_anchor = (probs * (log_probs - anc_log_probs)).sum(dim=-1).mean()
                actor_loss = -torch.min(surr1, surr2).mean() - cfg.entropy_coef * entropy + float(kl_coef) * kl_anchor

                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor_parameters(), cfg.max_grad_norm)
                actor_opt.step()

                # Decoupled critic step (zero gradient into actor; HL-Gauss CE or Huber SmoothL1)
                huber_beta = float(getattr(cfg, "critic_huber_beta", 1.0))
                critic_loss = cfg.value_coef * model.value_loss(s_mb, z_mb, h_mb, ret_mb, huber_beta=huber_beta)

                critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_clip = float(getattr(cfg, "critic_max_grad_norm", cfg.max_grad_norm))
                torch.nn.utils.clip_grad_norm_(model.critic_parameters(), critic_clip)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Diplomacy & Alliance Collaboration Reranker (policy_diplo.cvnn)")
    parser.add_argument("--logs", type=Path, required=True, help="Directory or file containing DTR1 .bin logs")
    parser.add_argument("--out", type=Path, required=True, help="Output policy_diplo.cvnn path")
    parser.add_argument("--init", type=Path, default=None, help="Optional initial policy_diplo.cvnn")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--hl-gauss", action="store_true", help="Use 21-bin HL-Gauss Pre-RMSNorm critic")
    args = parser.parse_args()

    model = (
        load_diplo_cvnn(args.init, use_hl_gauss=args.hl_gauss)
        if (args.init and args.init.exists())
        else DiploCollabNet(use_hl_gauss=args.hl_gauss)
    )
    log_files = [args.logs] if args.logs.is_file() else sorted(args.logs.glob("*.bin"))
    records: List[DiploTrajRecord] = []
    for lf in log_files:
        records.extend(load_dtr1_records(lf))
    if not records:
        raise SystemExit(f"No DTR1 records found under {args.logs}")

    cfg = DiploPPOConfig(ppo_epochs=args.epochs, actor_lr=args.lr)
    actor_opt = torch.optim.AdamW(model.actor_parameters(), lr=cfg.actor_lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(model.critic_parameters(), lr=cfg.critic_lr, weight_decay=1e-2)
    rewards = compute_diplo_rewards(records, horizon_turns=cfg.horizon_turns)
    metrics = ppo_update_diplo(model, records, rewards, actor_opt, critic_opt, cfg=cfg)
    save_diplo_cvnn(model, args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes) | metrics={metrics}")


if __name__ == "__main__":
    main()
