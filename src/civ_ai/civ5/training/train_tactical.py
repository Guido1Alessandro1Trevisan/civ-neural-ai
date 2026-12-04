"""Local Battle-Swing PPO Trainer for the Tactical Combat Micro Reranker.

Trains `TacticalMicroNet` (`policy_tactical.cvnn`, magic "TMNN" v1) on `TTR1`
trajectory logs covering all 3 combat domains:
  - TH0_LAND_ASSIGN:         Land melee/ranged/siege/retreat/flank/city-capture
  - TH1_NAVAL_AMPHIB_ASSIGN: Naval, amphibious, embarked escort, carrier & submarine
  - TH2_AIR_CARRIER_ASSIGN:  Air strikes, bombers, missiles, fighter air-sweep/intercept
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from civ_ai.civ5.models.tactical import (
    CAND_IDX,
    CTX_IDX,
    D_C,
    D_OUTCOME,
    D_S,
    DOM_AIR,
    DOM_CARRIER,
    DOM_EMBARKED,
    DOM_LAND,
    DOM_MISSILE,
    DOM_SEA,
    DOM_SIEGE_OR_RNG,
    DOM_SUBMARINE,
    HOOK_NAMES,
    MAX_CANDS,
    NUM_HOOKS,
    OUTCOME_IDX,
    TH0_LAND_ASSIGN,
    TH1_NAVAL_AMPHIB_ASSIGN,
    TH2_AIR_CARRIER_ASSIGN,
    TacticalMicroNet,
    TacticalTrajRecord,
    load_ttr1,
    normalize_base_scores,
)


# ---------------------------------------------------------------------------
# Local Battle-Swing Reward Shaping
# ---------------------------------------------------------------------------
def compute_tactical_reward(rec: TacticalTrajRecord) -> float:
    """Compute local battle-swing scalar reward for a single TTR1 decision.

    Rewards:
      + Kill confirmations (removes enemy action economy)
      + Favorable HP trades (damage dealt vs self damage taken)
      + Protecting ranged/siege units & loaded aircraft carriers from melee/sub exposure
      + Escorting embarked land armies / settlers
      + City defense / coastal bombardment / capture timing
      + Fighter air-sweep clearing enemy air cover & avoiding AA interception suicide

    Heavily penalizes:
      - Suiciding wounded units into next-turn lethal exposure
      - Exposing ranged/siege units or loaded carriers to adjacent enemies
      - Abandoning embarked units in danger
      - Flying bombers/missiles into heavy Anti-Air / Interceptor traps
    """
    s = rec.s
    c = rec.cands[rec.chosen_idx]
    out = rec.outcome

    r = 0.0

    # 1. Kill confirmation & HP trade
    kill_conf = max(float(out[OUTCOME_IDX["kills_confirmed"]]), float(c[CAND_IDX["kill_confirm"]]))
    dmg_dealt = max(float(out[OUTCOME_IDX["enemy_hp_stripped"]]), float(c[CAND_IDX["dmg_dealt_norm"]]))
    self_dmg = max(float(out[OUTCOME_IDX["self_hp_lost"]]), float(c[CAND_IDX["dmg_taken_norm"]]))
    r += 1.60 * kill_conf
    r += 1.15 * dmg_dealt - 0.90 * self_dmg

    # 2. Survival vs suicide death (heavier penalty when already wounded)
    is_wounded = float(s[CTX_IDX["is_wounded"]]) > 0.5
    lethal_exp = float(c[CAND_IDX["next_turn_lethal"]]) > 0.5
    if lethal_exp:
        # Allow rare high-value city capture or kill-confirm trade, still heavily penalized if wounded
        r -= 2.80 if is_wounded else 2.00
    else:
        r += 0.35 * float(out[OUTCOME_IDX["survived_no_lethal"]])
        if is_wounded and float(c[CAND_IDX["is_move_or_retreat"]]) > 0.5:
            # Reward wounded unit retreating to lower danger / friendly coast
            r += 0.65 * max(0.0, float(s[CTX_IDX["cur_plot_danger_norm"]]) - float(c[CAND_IDX["next_turn_danger_norm"]]))

    # 3. Protecting fragile high-value units (ranged, siege, aircraft carriers)
    is_fragile = (
        float(s[CTX_IDX["is_ranged"]]) > 0.5
        or float(s[CTX_IDX["is_siege"]]) > 0.5
        or float(s[CTX_IDX["is_carrier_or_loaded"]]) > 0.5
    )
    if is_fragile:
        enemy_adj = float(c[CAND_IDX["enemy_adj_dest"]])
        if enemy_adj > 0.0:
            r -= 1.40 * min(enemy_adj, 1.5)
        else:
            r += 0.45
        if float(s[CTX_IDX["is_carrier_or_loaded"]]) > 0.5:
            # Extra penalty if loaded carrier is exposed to submarine/destroyer threat
            r -= 1.50 * float(c[CAND_IDX["anti_air_threat"]])
    r += 0.30 * float(out[OUTCOME_IDX["ranged_or_carrier_safe"]])

    # 4. Naval / Amphibious embarked escort & coastal safety
    if rec.hook_id == TH1_NAVAL_AMPHIB_ASSIGN:
        embarked_nearby = float(s[CTX_IDX["embarked_or_carrier_nearby"]]) > 0.5
        escort_prox = float(c[CAND_IDX["coastal_or_escort_prox"]])
        if embarked_nearby:
            r += 1.25 * escort_prox if escort_prox > 0.5 else -1.10
        if float(s[CTX_IDX["is_embarked"]]) > 0.5 and lethal_exp:
            r -= 1.50  # Unescorted embarked suicide
        r += 0.50 * float(out[OUTCOME_IDX["embarked_escort_saved"]])

    # 5. Flanking & terrain defense on land
    if rec.hook_id == TH0_LAND_ASSIGN:
        r += 0.25 * float(c[CAND_IDX["terrain_def_norm"]])
        if float(c[CAND_IDX["is_attack"]]) > 0.5:
            r += 0.20 * float(c[CAND_IDX["flank_friendly_adj"]])

    # 6. City pressure / defense / capture
    if float(c[CAND_IDX["is_city_target"]]) > 0.5:
        r += 0.90 if kill_conf > 0.5 else 0.35 * dmg_dealt
    r += 0.40 * float(out[OUTCOME_IDX["city_pressure_or_capture"]])

    # 7. Air / Bomber / Missile / Fighter Air-Strike Anti-Air avoidance
    if rec.hook_id == TH2_AIR_CARRIER_ASSIGN:
        aa_threat = float(c[CAND_IDX["anti_air_threat"]])
        if aa_threat > 0.4:
            # Penalize all air strikes (bombers, fighters, missiles) flying into heavy AA / interceptors
            r -= 1.65 * aa_threat
        r += 0.45 * float(out[OUTCOME_IDX["aa_avoided_or_swept"]])

    return float(np.clip(r, -6.0, 6.0))


# ---------------------------------------------------------------------------
# PPO Config & Trainer
# ---------------------------------------------------------------------------
@dataclass
class TacticalPPOConfig:
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    kl_r3_coef: float = 0.25
    target_kl: float = 0.03
    max_grad_norm: float = 1.0
    critic_max_grad_norm: float = 0.5
    critic_huber_beta: float = 1.0
    ppo_epochs: int = 4
    batch_size: int = 64
    beta_min: float = 0.0
    beta_max: float = 0.5


def collate_ttr1_batch(
    records: Sequence[TacticalTrajRecord],
    device: torch.device,
    rewards_override: Optional[np.ndarray] = None,
) -> Dict[str, torch.Tensor]:
    n = len(records)
    max_k = min(MAX_CANDS, max(r.cands.shape[0] for r in records))
    s_arr = np.zeros((n, D_S), dtype=np.float32)
    c_arr = np.zeros((n, max_k, D_C), dtype=np.float32)
    base_arr = np.zeros((n, max_k), dtype=np.float32)
    mask_arr = np.zeros((n, max_k), dtype=np.bool_)
    hook_arr = np.zeros((n,), dtype=np.int64)
    act_arr = np.zeros((n,), dtype=np.int64)
    old_lp_arr = np.zeros((n,), dtype=np.float32)
    temp_arr = np.ones((n,), dtype=np.float32)
    rew_arr = np.zeros((n,), dtype=np.float32)

    for i, r in enumerate(records):
        k = min(max_k, r.cands.shape[0])
        s_arr[i] = r.s
        c_arr[i, :k] = r.cands[:k]
        base_arr[i, :k] = r.base_scores[:k]
        mask_arr[i, :k] = True
        hook_arr[i] = r.hook_id
        act_arr[i] = min(r.chosen_idx, k - 1)
        old_lp_arr[i] = r.log_prob
        temp_arr[i] = max(1e-3, r.temp)
        if rewards_override is None:
            rew_arr[i] = compute_tactical_reward(r)

    if rewards_override is not None:
        rew_arr = np.asarray(rewards_override, dtype=np.float32).reshape(n)

    return {
        "s": torch.from_numpy(s_arr).to(device),
        "cands": torch.from_numpy(c_arr).to(device),
        "base_scores": torch.from_numpy(base_arr).to(device),
        "mask": torch.from_numpy(mask_arr).to(device),
        "hook_ids": torch.from_numpy(hook_arr).to(device),
        "actions": torch.from_numpy(act_arr).to(device),
        "old_log_probs": torch.from_numpy(old_lp_arr).to(device),
        "temps": torch.from_numpy(temp_arr).to(device),
        "rewards": torch.from_numpy(rew_arr).to(device),
    }


class TacticalPPOTrainer:
    """Clipped PPO trainer with decoupled actor/critic optimizers and r3 KL anchor."""

    def __init__(
        self,
        model: TacticalMicroNet,
        cfg: Optional[TacticalPPOConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg or TacticalPPOConfig()
        self.device = device or torch.device("cpu")
        self.model.to(self.device)

        actor_decay = [
            p for name, p in self.model.named_parameters()
            if not name.startswith("value_head.") and p.ndim >= 2
        ]
        actor_no_decay = [
            p for name, p in self.model.named_parameters()
            if not name.startswith("value_head.") and p.ndim < 2
        ]
        critic_decay = [
            p for _, p in self.model.value_head.named_parameters()
            if p.ndim >= 2
        ]
        critic_no_decay = [
            p for _, p in self.model.value_head.named_parameters()
            if p.ndim < 2
        ]
        self.opt_actor = torch.optim.AdamW(
            [
                {"params": actor_decay, "lr": self.cfg.lr_actor, "weight_decay": 1e-2},
                {"params": actor_no_decay, "lr": self.cfg.lr_actor, "weight_decay": 0.0},
            ],
            lr=self.cfg.lr_actor,
        )
        self.opt_critic = torch.optim.AdamW(
            [
                {"params": critic_decay, "lr": self.cfg.lr_critic, "weight_decay": 1e-2},
                {"params": critic_no_decay, "lr": self.cfg.lr_critic, "weight_decay": 0.0},
            ],
            lr=self.cfg.lr_critic,
        )

    def update(
        self,
        records: Sequence[TacticalTrajRecord],
        rewards_override: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        if not records:
            return {"num_records": 0.0}

        self.model.train()
        batch = collate_ttr1_batch(records, self.device, rewards_override=rewards_override)
        n = len(records)

        use_hl_scale = bool(getattr(self.model, "use_hl_gauss", False))
        hl_scale = 3.0 if use_hl_scale else 1.0
        with torch.no_grad():
            _, _, init_values = self.model.forward_mixed(
                batch["hook_ids"], batch["s"], batch["cands"], batch["base_scores"], batch["mask"]
            )
            advantages = batch["rewards"] - (init_values * hl_scale)
            if n > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)

        tot_pi_loss = 0.0
        tot_vf_loss = 0.0
        tot_ent = 0.0
        tot_kl = 0.0
        tot_approx_kl = 0.0
        steps = 0

        for _ in range(self.cfg.ppo_epochs):
            epoch_approx_kl = 0.0
            epoch_steps = 0
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.cfg.batch_size):
                idx = perm[start : start + self.cfg.batch_size]
                s_b = batch["s"][idx]
                c_b = batch["cands"][idx]
                base_b = batch["base_scores"][idx]
                mask_b = batch["mask"][idx]
                hook_b = batch["hook_ids"][idx]
                act_b = batch["actions"][idx]
                old_lp_b = batch["old_log_probs"][idx]
                temp_b = batch["temps"][idx].unsqueeze(-1)
                rew_b = batch["rewards"][idx]
                adv_b = advantages[idx]

                logits, _, values = self.model.forward_mixed(hook_b, s_b, c_b, base_b, mask_b)
                scaled_logits = logits / temp_b
                scaled_logits = scaled_logits.masked_fill(~mask_b, -1e9)
                log_probs = F.log_softmax(scaled_logits, dim=-1)
                probs = log_probs.exp()

                new_lp = log_probs.gather(1, act_b.unsqueeze(1)).squeeze(1)
                log_ratio = (new_lp - old_lp_b).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_b
                pi_loss = -torch.min(surr1, surr2).mean()

                # Entropy over valid candidates only
                ent = -(probs * log_probs.masked_fill(~mask_b, 0.0)).sum(dim=-1).mean()

                # KL anchor to r3 baseline policy
                base_scaled = (base_b / temp_b).masked_fill(~mask_b, -1e9)
                base_lp = F.log_softmax(base_scaled, dim=-1)
                kl_r3 = (probs * (log_probs - base_lp).masked_fill(~mask_b, 0.0)).sum(dim=-1).mean()

                actor_loss = pi_loss - self.cfg.ent_coef * ent + self.cfg.kl_r3_coef * kl_r3
                huber_beta = float(getattr(self.cfg, "critic_huber_beta", 1.0))
                if use_hl_scale:
                    vf_loss = self.model.value_loss(
                        s_b, hook_b, (rew_b / hl_scale).clamp(-2.0, 2.0), huber_beta=huber_beta
                    )
                else:
                    vf_loss = F.smooth_l1_loss(values, rew_b, beta=huber_beta)

                self.opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for name, p in self.model.named_parameters() if not name.startswith("value_head.")],
                    self.cfg.max_grad_norm,
                )
                self.opt_actor.step()

                self.opt_critic.zero_grad(set_to_none=True)
                (self.cfg.vf_coef * vf_loss).backward()
                critic_clip = float(getattr(self.cfg, "critic_max_grad_norm", self.cfg.max_grad_norm))
                nn.utils.clip_grad_norm_(self.model.value_head.parameters(), critic_clip)
                self.opt_critic.step()

                with torch.no_grad():
                    self.model.beta.clamp_(self.cfg.beta_min, self.cfg.beta_max)
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

                tot_pi_loss += float(pi_loss.item())
                tot_vf_loss += float(vf_loss.item())
                tot_ent += float(ent.item())
                tot_kl += float(kl_r3.item())
                tot_approx_kl += approx_kl
                epoch_approx_kl += approx_kl
                steps += 1
                epoch_steps += 1

            if (
                self.cfg.target_kl > 0.0
                and epoch_steps > 0
                and (epoch_approx_kl / epoch_steps) > self.cfg.target_kl * 1.5
            ):
                break

        metrics: Dict[str, float] = {
            "num_records": float(n),
            "mean_reward": float(batch["rewards"].mean().item()),
            "pi_loss": tot_pi_loss / max(1, steps),
            "vf_loss": tot_vf_loss / max(1, steps),
            "entropy": tot_ent / max(1, steps),
            "kl_r3": tot_kl / max(1, steps),
            "approx_kl": tot_approx_kl / max(1, steps),
        }
        for h in range(NUM_HOOKS):
            h_mask = batch["hook_ids"] == h
            if h_mask.any():
                metrics[f"reward_{HOOK_NAMES[h]}"] = float(batch["rewards"][h_mask].mean().item())
        return metrics


# ---------------------------------------------------------------------------
# Synthetic Combined-Arms Battle Generator (Land + Naval/Amphib + Air/Carrier)
# ---------------------------------------------------------------------------
def generate_synthetic_ttr1_batch(
    model: TacticalMicroNet,
    num_records: int = 96,
    seed: int = 42,
) -> List[TacticalTrajRecord]:
    """Generate realistic synthetic TTR1 combat records across all 3 hooks."""
    rng = np.random.default_rng(seed)
    records: List[TacticalTrajRecord] = []
    model.eval()

    for i in range(num_records):
        hook_id = i % NUM_HOOKS
        k = int(rng.integers(3, 8))
        s = np.zeros(D_S, dtype=np.float32)
        cands = np.zeros((k, D_C), dtype=np.float32)
        raw_scores = rng.uniform(-50.0, 260.0, size=(k,)).astype(np.float32)

        hp_frac = float(rng.uniform(0.18, 1.0))
        s[CTX_IDX["unit_hp_frac"]] = hp_frac
        s[CTX_IDX["is_wounded"]] = 1.0 if hp_frac < 0.5 else 0.0
        s[CTX_IDX["unit_strength_norm"]] = float(rng.uniform(0.3, 1.5))
        s[CTX_IDX["unit_moves_frac"]] = float(rng.uniform(0.3, 1.0))
        s[CTX_IDX["cur_plot_danger_norm"]] = float(rng.uniform(0.0, 1.3))
        s[CTX_IDX["cur_plot_lethal"]] = 1.0 if s[CTX_IDX["cur_plot_danger_norm"]] >= hp_frac else 0.0
        s[CTX_IDX["era_norm"]] = float(rng.uniform(0.2, 1.0))
        s[CTX_IDX["aggression_norm"]] = float(rng.uniform(0.3, 1.0))

        if hook_id == TH0_LAND_ASSIGN:
            dom_flags = DOM_LAND | (DOM_SIEGE_OR_RNG if (i % 2 == 0) else 0)
            s[CTX_IDX["domain_land"]] = 1.0
            if i % 2 == 0:
                s[CTX_IDX["is_ranged"]] = 1.0
            else:
                s[CTX_IDX["is_melee"]] = 1.0
            # Candidate 0: strong kill confirm or safe retreat if wounded
            cands[0, CAND_IDX["is_attack"]] = 0.0 if hp_frac < 0.4 else 1.0
            cands[0, CAND_IDX["is_move_or_retreat"]] = 1.0 if hp_frac < 0.4 else 0.0
            cands[0, CAND_IDX["kill_confirm"]] = 0.0 if hp_frac < 0.4 else 1.0
            cands[0, CAND_IDX["dmg_dealt_norm"]] = 0.0 if hp_frac < 0.4 else 0.65
            cands[0, CAND_IDX["next_turn_danger_norm"]] = 0.10
            cands[0, CAND_IDX["terrain_def_norm"]] = 0.50
            # Candidate 1: suicide exposure
            cands[1, CAND_IDX["is_attack"]] = 1.0
            cands[1, CAND_IDX["dmg_dealt_norm"]] = 0.25
            cands[1, CAND_IDX["dmg_taken_norm"]] = 0.55
            cands[1, CAND_IDX["next_turn_danger_norm"]] = 1.25
            cands[1, CAND_IDX["next_turn_lethal"]] = 1.0
            cands[1, CAND_IDX["enemy_adj_dest"]] = 0.75
        elif hook_id == TH1_NAVAL_AMPHIB_ASSIGN:
            is_carrier = (i % 3 == 0)
            is_sub = (i % 3 == 1)
            dom_flags = DOM_SEA | (DOM_CARRIER if is_carrier else 0) | (DOM_SUBMARINE if is_sub else 0)
            s[CTX_IDX["domain_sea"]] = 1.0
            s[CTX_IDX["is_carrier_or_loaded"]] = 1.0 if is_carrier else 0.0
            s[CTX_IDX["is_submarine"]] = 1.0 if is_sub else 0.0
            s[CTX_IDX["embarked_or_carrier_nearby"]] = 1.0
            # Candidate 0: escort embarked / protect carrier safely
            cands[0, CAND_IDX["is_move_or_retreat"]] = 1.0 if is_carrier else 0.0
            cands[0, CAND_IDX["is_attack"]] = 0.0 if is_carrier else 1.0
            cands[0, CAND_IDX["kill_confirm"]] = 0.0 if is_carrier else 1.0
            cands[0, CAND_IDX["dmg_dealt_norm"]] = 0.0 if is_carrier else 0.70
            cands[0, CAND_IDX["coastal_or_escort_prox"]] = 1.0
            cands[0, CAND_IDX["next_turn_danger_norm"]] = 0.15
            # Candidate 1: abandon embarked / expose carrier to submarine
            cands[1, CAND_IDX["is_attack"]] = 1.0
            cands[1, CAND_IDX["next_turn_lethal"]] = 1.0
            cands[1, CAND_IDX["anti_air_threat"]] = 0.90 if is_carrier else 0.0
            cands[1, CAND_IDX["enemy_adj_dest"]] = 0.75
        else:
            is_fighter = (i % 2 == 0)
            dom_flags = DOM_AIR | (0 if is_fighter else DOM_MISSILE)
            s[CTX_IDX["is_air"]] = 1.0
            s[CTX_IDX["air_sweep_or_intercept"]] = 1.0 if is_fighter else 0.0
            s[CTX_IDX["is_missile_or_bomber"]] = 0.0 if is_fighter else 1.0
            # Candidate 0: clean bomber strike (low AA) or fighter sweep
            cands[0, CAND_IDX["is_attack"]] = 1.0
            cands[0, CAND_IDX["kill_confirm"]] = 1.0
            cands[0, CAND_IDX["dmg_dealt_norm"]] = 0.75
            cands[0, CAND_IDX["anti_air_threat"]] = 0.05
            cands[0, CAND_IDX["air_sweep_or_intercept_cand"]] = 1.0 if is_fighter else 0.0
            # Candidate 1: bomber suicide into heavy Mobile SAM / Destroyer AA
            cands[1, CAND_IDX["is_attack"]] = 1.0
            cands[1, CAND_IDX["dmg_dealt_norm"]] = 0.30
            cands[1, CAND_IDX["dmg_taken_norm"]] = 0.70
            cands[1, CAND_IDX["anti_air_threat"]] = 1.25
            cands[1, CAND_IDX["next_turn_lethal"]] = 1.0

        # Remaining candidates: random neutral options
        for j in range(2, k):
            cands[j, CAND_IDX["is_move_or_retreat"]] = 1.0
            cands[j, CAND_IDX["next_turn_danger_norm"]] = float(rng.uniform(0.1, 0.7))
        for j in range(k):
            cands[j, CAND_IDX["r3_score_norm"]] = float(np.clip(raw_scores[j] / 500.0, -3.0, 3.0))

        base_scores = normalize_base_scores(raw_scores)
        with torch.no_grad():
            logits, _ = model.forward_hook(
                hook_id,
                torch.from_numpy(s).unsqueeze(0),
                torch.from_numpy(cands).unsqueeze(0),
                torch.from_numpy(base_scores).unsqueeze(0),
            )
            log_probs = F.log_softmax(logits.squeeze(0), dim=-1)
            probs = log_probs.exp().numpy()
            chosen = int(rng.choice(k, p=probs))
            lp = float(log_probs[chosen].item())

        ch = cands[chosen]
        outcome = np.zeros(D_OUTCOME, dtype=np.float32)
        outcome[OUTCOME_IDX["kills_confirmed"]] = ch[CAND_IDX["kill_confirm"]]
        outcome[OUTCOME_IDX["enemy_hp_stripped"]] = ch[CAND_IDX["dmg_dealt_norm"]]
        outcome[OUTCOME_IDX["self_hp_lost"]] = ch[CAND_IDX["dmg_taken_norm"]]
        outcome[OUTCOME_IDX["survived_no_lethal"]] = -1.0 if ch[CAND_IDX["next_turn_lethal"]] > 0.5 else 1.0
        outcome[OUTCOME_IDX["ranged_or_carrier_safe"]] = -1.0 if ch[CAND_IDX["enemy_adj_dest"]] > 0.0 else 1.0
        outcome[OUTCOME_IDX["embarked_escort_saved"]] = 1.0 if ch[CAND_IDX["coastal_or_escort_prox"]] > 0.5 else 0.0
        outcome[OUTCOME_IDX["city_pressure_or_capture"]] = ch[CAND_IDX["is_city_target"]]
        outcome[OUTCOME_IDX["aa_avoided_or_swept"]] = -1.0 if ch[CAND_IDX["anti_air_threat"]] > 0.5 else 1.0

        records.append(
            TacticalTrajRecord(
                turn=100 + i,
                player_id=i % 6,
                domain_flags=dom_flags,
                hook_id=hook_id,
                chosen_idx=chosen,
                temp=1.0,
                log_prob=lp,
                s=s,
                outcome=outcome,
                base_scores=base_scores,
                cands=cands,
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TacticalMicroNet (policy_tactical.cvnn) via PPO")
    parser.add_argument("--logs", nargs="*", default=[], help="Paths to TTR1 trajectory log files")
    parser.add_argument("--init-weights", type=str, default=None, help="Optional initial policy_tactical.cvnn")
    parser.add_argument("--out-weights", type=str, default="policy_tactical.cvnn", help="Output .cvnn path")
    parser.add_argument("--synthetic", type=int, default=0, help="Generate N synthetic records if > 0")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per update")
    parser.add_argument("--hl-gauss", action="store_true", help="Use 21-bin HL-Gauss Pre-RMSNorm critic")
    args = parser.parse_args()

    model = (
        TacticalMicroNet.load_cvnn(args.init_weights, use_hl_gauss=args.hl_gauss)
        if args.init_weights
        else TacticalMicroNet(use_hl_gauss=args.hl_gauss)
    )
    records: List[TacticalTrajRecord] = []
    for p in args.logs:
        if Path(p).exists():
            records.extend(load_ttr1(p))
    if args.synthetic > 0:
        records.extend(generate_synthetic_ttr1_batch(model, num_records=args.synthetic))

    if not records:
        raise SystemExit("No TTR1 records provided (pass --logs or --synthetic N)")

    trainer = TacticalPPOTrainer(model, TacticalPPOConfig(ppo_epochs=args.epochs))
    metrics = trainer.update(records)
    nbytes = model.export_cvnn(args.out_weights)
    print(f"Updated policy_tactical.cvnn ({nbytes} bytes): {metrics}")


if __name__ == "__main__":
    main()
