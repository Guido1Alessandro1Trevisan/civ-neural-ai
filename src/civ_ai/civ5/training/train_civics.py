"""PPO Trainer for the Pantheon, Religion Belief & World Congress Reranker (`policy_civics.cvnn`).

Trains on `CFR1` trajectory logs emitted by `CivCivicsFaithPolicy.h` using clipped PPO with
GAE-lambda and a decoupled critic (`CivicsValueHead`), then exports `policy_civics.cvnn`:
  - CFH0_PANTHEON_BELIEF: Rewards high-ROI Pantheon/Founder/Follower/Enhancer/Reformation
      beliefs matched to empire context (early faith/food/prod snowball, coastal/terrain match,
      wonder/science/culture/military synergy) and medium-horizon yield & score growth.
  - CFH1_WORLD_CONGRESS : Rewards sanctioning/slowing the #1 runaway leader, protecting
      ourselves from self-harming sanctions, leveraging delegate share, and aligning
      resolutions with our empire's science/culture/diplomacy/military strengths.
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

from civ_ai.civ5.models.civics import (
    CFH0_PANTHEON_BELIEF,
    CFH1_WORLD_CONGRESS,
    CONGRESS_VOTE,
    CivicsFaithNet,
    CivicsTrajRecord,
    load_cfr1_records,
    load_civics_cvnn,
    save_civics_cvnn,
)


@dataclass
class CivicsPPOConfig:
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
    horizon_turns: int = 30


def compute_civics_rewards(
    records: Sequence[CivicsTrajRecord],
    terminal_win_bonus: Optional[Dict[int, float]] = None,
    horizon_turns: int = 30,
) -> np.ndarray:
    """Compute per-step rewards combining medium-horizon empirical deltas + strategic shaping.

    Outcome vector layout (CivCivicsFaithPolicy.h):
      outcome[0]: own score / 1000
      outcome[1]: own score / leader_score
      outcome[2]: leader_score / mean_score
      outcome[3]: faith/turn / 80
      outcome[4]: science/turn / 100
      outcome[5]: culture/turn / 100
      outcome[6]: gold/turn / 100
      outcome[7]: excess happiness / 20
      outcome[8]: cities / 10
      outcome[9]: cs_allies / 8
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
            d_faith = float(fut_out[3] - cur_out[3])
            d_sci = float(fut_out[4] - cur_out[4])
            d_cult = float(fut_out[5] - cur_out[5])
            d_gold = float(fut_out[6] - cur_out[6])
            d_happy = float(fut_out[7] - cur_out[7])

            r_emp = (
                2.0 * d_rel_score
                + 0.5 * d_runaway
                + 0.35 * d_faith
                + 0.45 * d_sci
                + 0.35 * d_cult
                + 0.25 * d_gold
                + 0.20 * d_happy
            )

            # 2. Strategic domain shaping
            r_shape = 0.0
            if rec.hook_id == CFH0_PANTHEON_BELIEF:
                # Rely on empirical r_emp + VP's map-aware base_scores (avoid static c[0..6] bias
                # that starves terrain/resource/improvement Pantheons).
                r_shape = 0.0

            elif rec.hook_id == CFH1_WORLD_CONGRESS:
                # Reward targeting/sanctioning #1 runaway leader, avoiding self-sanctions,
                # and supporting resolutions matching our empire strengths.
                targets_leader = float(c[0])   # +1 sanctions #1 leader, -1 helps #1 leader (already signed by bEnact)
                targets_self = float(c[1])     # +1 enact self-sanction, -1 repeal self-sanction (or unsigned +1 in legacy logs)
                enact_sign = 1.0 if float(c[2]) > 0.5 else -1.0
                eff_targets_self = abs(targets_self) * enact_sign
                vote_dir = float(c[3])         # +1 yes/enact, -1 no/oppose
                is_vote = (rec.subtype == CONGRESS_VOTE)

                # If voting NO on an enact self-sanction (or YES on repealing it), that's defensive (+)
                if is_vote:
                    self_term = -1.2 * eff_targets_self * vote_dir
                    leader_term = 0.9 * targets_leader * vote_dir
                else:
                    self_term = -1.4 * eff_targets_self
                    leader_term = 1.0 * targets_leader

                # Align science/culture/diplomacy impacts with personality & standing (sign-flipped for REPEAL)
                dir_sign = (vote_dir if is_vote else 1.0) * enact_sign
                sci_align = float(c[4]) * (0.5 + 2.0 * float(rec.z[1])) * dir_sign
                cult_align = float(c[5]) * (0.5 + 2.0 * float(rec.z[5])) * dir_sign
                diplo_align = float(c[6]) * (0.4 + float(c[9]) + 2.0 * float(rec.z[9])) * dir_sign
                self_choice_bonus = 0.4 * float(c[14])

                r_shape = self_term + leader_term + 0.25 * (sci_align + cult_align + diplo_align) + self_choice_bonus

            rewards[i] = float(np.clip(r_emp + r_shape, -5.0, 5.0))

        if terminal_win_bonus and pid in terminal_win_bonus and m > 0:
            rewards[idxs[-1]] += float(terminal_win_bonus[pid])

    return rewards


def compute_gae_by_player(
    records: Sequence[CivicsTrajRecord],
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


def ppo_update_civics(
    model: CivicsFaithNet,
    records: Sequence[CivicsTrajRecord],
    rewards: np.ndarray,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    cfg: CivicsPPOConfig = CivicsPPOConfig(),
    device: Optional[torch.device] = None,
    anchor: Optional[CivicsFaithNet] = None,
    kl_coef: float = 0.0,
) -> Dict[str, float]:
    """Run one PPO update (multiple epochs over minibatches grouped by (hook_id, num_cands))."""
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
    parser = argparse.ArgumentParser(
        description="Train Pantheon, Religion Belief & World Congress Reranker (policy_civics.cvnn)"
    )
    parser.add_argument("--logs", type=Path, required=True, help="Directory or file containing CFR1 .bin logs")
    parser.add_argument("--out", type=Path, required=True, help="Output policy_civics.cvnn path")
    parser.add_argument("--init", type=Path, default=None, help="Optional initial policy_civics.cvnn")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--hl-gauss", action="store_true", help="Use 21-bin HL-Gauss Pre-RMSNorm critic")
    args = parser.parse_args()

    model = (
        load_civics_cvnn(args.init, use_hl_gauss=args.hl_gauss)
        if (args.init and args.init.exists())
        else CivicsFaithNet(use_hl_gauss=args.hl_gauss)
    )
    log_files = [args.logs] if args.logs.is_file() else sorted(args.logs.glob("*.bin"))
    records: List[CivicsTrajRecord] = []
    for lf in log_files:
        records.extend(load_cfr1_records(lf))
    if not records:
        raise SystemExit(f"No CFR1 records found under {args.logs}")

    cfg = CivicsPPOConfig(ppo_epochs=args.epochs, actor_lr=args.lr)
    actor_opt = torch.optim.AdamW(model.actor_parameters(), lr=cfg.actor_lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(model.critic_parameters(), lr=cfg.critic_lr, weight_decay=1e-2)
    rewards = compute_civics_rewards(records, horizon_turns=cfg.horizon_turns)
    metrics = ppo_update_civics(model, records, rewards, actor_opt, critic_opt, cfg=cfg)
    save_civics_cvnn(model, args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes) | metrics={metrics}")


if __name__ == "__main__":
    main()
