# FoW-Safe Search–Learn–Search, 2×2 Architecture Factorial & AlphaStar Specialist League Spec

> **Status:** Authoritative Engineering Spec (Track 3) — grounded in live read-only audits of `civ5-controller` (`s22c_v25_2_vwin20_ppo`, `track4M/L/K/H/G`, `track4_vgs_deity`, `cf_causal_50loss_v1`, and 2,764-line `scripts/fc_value_guided_search.py`).
> **Immediate Gate Verdict on `$180` Search Allocation:** **`BLOCK` (`6/6` checks failed — see §1 & §2). Spend `$0` on search until Critic Calibration Gate S0 + FoW Belief-Resampling Protocol pass.**

---

## 1. Empirical Audit: Does Our `+0.476 val_EV` / `0.931 AUROC` Critic Actually Rank Counterfactual Actions by Eventual Victory?

**Short answer: No. We have zero evidence that our current critic ranks counterfactual actions from the same state better than a 50/50 coin flip, and zero evidence that VGS converts games into non-time victories.**

### 1.1 Dissecting Online RL Critic Metrics (`s22c_v25_2_vwin20_ppo/iter_0002`)

Audited via `scripts/audit_critic_ranking_and_fow_search.py` on live `runs/online_rl/s22c_v25_2_vwin20_ppo/iter_0002/{metrics.json,batch.npz}` (`N = 188,185` decisions across `144` episodes, `n_val = 13,578`):

| Metric | Live Value (`iter_0002`) | What It Actually Measures | Why It Does **Not** Prove Search-Ready Action Ranking |
|---|---:|---|---|
| `val_explained_variance` | **`+0.47632`** | Explained variance of `V_win` against shaped `deity_v4_monotone` MC returns (`mean=0.634, std=0.336`) across **unpaired states from different maps/difficulties/turns** | **`65.24%` (`R²=0.6524`)** of return variance is between the 4 coarse outcome classes (`elim=-1` mean `0.405`, `surv=0` mean `0.479`, `TIME win=1` mean `0.944`, `non-time win=2` mean `1.916`). Separating dead games from Prince TIME wins is trivial and says nothing about ranking two actions at the same fork. |
| `val_cap_risk_auroc` | **`0.93082`** | Binary AUROC of predicting Seat-0 capital loss within 20 turns (`pos = 6.14%`, `10,402/169,508`) | **Imminent-crisis detector**: once an enemy siege stack is visible next to a low-HP capital on `T_cap - 10 .. T_cap - 1`, impending death is obvious in FoW features. Does not rank which decision 20–60 turns earlier converts to a win. |
| `val_win_brier` | **`0.13320`** | Brier score of `P(V_win >= 0.7196)` vs binary `official_outcome > 0` (`BSS = +0.4041` over constant `0.22354`) | **`23/26` (`88.5%`) of winning episodes are Prince TIME wins** (`diff_id=0, outcome=1`). Only **`1/144` (`0.7%`)** episode is an official non-time win, and **`0/32` (`0.0%`)** Deity episodes won. |
| `val_cf_rank_loss` / `val_cf_active_mb_frac` | **`null` / `null`** | Held-out pairwise counterfactual ranking loss | **Completely unmeasured during online PPO** (`cf_rank_coef = 0.0`). |

### 1.2 Live VGS Stage-1 vs Stage-2 Empirical Ranking Audit (`109` Searched Positions, `$3.78` Spend)

Audited across all 5 live `BeamSearchResult` runs (`track4M`, `track4L`, `track4K`, `track4H`, `track4G`) plus `track4_vgs_deity`:

| Run | Pos | Spend ($) | Cross-Pos Spearman `(S1_comp, S2)` | **Within-Pos Δ Spearman `(ΔS1_comp, ΔS2)`** | **Pairwise Acc (Beams / +Base)** | **NDCG@1 (+Base)** | Top-1 Repeatable | `ordinary` Won DPO Pairs | Official / Non-Time Win Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `track4M_vgs_v25_king_pangaea_capl` | 16 | `$0.181` | `+0.7315` (`v:+0.8716`) | **`+0.1281`** (`v:+0.0418`, per-pos `-0.0096`) | **`25.0%` / `46.6%`** | **`0.4388`** | `1/16` (`6.3%`) | `9/25` (`36.0%`) | **`0 / 0`** |
| `track4L_vgs_v25_s16mv3` | 18 | `$0.264` | `+0.7591` | **`-0.0450`** | **`53.6%` / `46.3%`** | **`0.5182`** | `2/18` (`11.1%`) | `16/28` (`57.1%`) | **`1` (TIME) `/ 0`** |
| `track4K_vgs_v25_s15bv2` | 18 | `$0.416` | `+0.5249` | **`+0.2024`** | **`40.0%` / `50.0%`** | **`0.5300`** | `1/18` (`5.6%`) | `10/26` (`38.5%`) | **`0 / 0`** |
| `track4H_vgs_v24_scale` | 27 | `$1.081` | `+0.6689` | **`-0.1425`** (`v:-0.0187`) | **`55.8%` / `50.0%`** | **`0.4631`** | `1/27` (`3.7%`) | `22/46` (`47.8%`) | **`0 / 0`** |
| `track4G_vgs_gate0` | 6 | — | `+0.4613` | `+0.8712` *(n=6 smoke)* | `60.0%` / `73.3%` | `0.6290` | `1/6` (`16.7%`) | `4/10` (`40.0%`) | **`0 / 0`** |
| **Pooled (5 VGS Runs)** | **85** | **`$1.942`** | **`+0.6291`** | **`+0.2028`** | **`46.6%` (`34.5/74`) / `50.0%` (`110/220`)** | **`0.4899`** | **`6/85` (`7.1%`)** | **`61/135` (`45.2%`)** | **`1` (TIME) `/ 0`** (`0.00 NT/$`) |
| `track4_vgs_deity` *(FoW ridge `r=0.70`)* | 24 | `$1.837` | *(ridge `r=0.6958`)* | — | — | — | `3/24` (`12.5%`) | — | **`0 / 0`** (`+1/24` cap any-RNG, `+0` both) |

**Three brutally honest findings:**
1. **The Cross-Position Illusion vs Within-Position Blindness:** In `track4M`, cross-position `Spearman(S1_v, S2_score) = +0.8716`, yet **within-position** `Spearman(ΔS1_v, ΔS2) = +0.0418`, `mean_per_position_spearman = -0.0096`, pairwise beam ranking is **`25.0%`**, and `NDCG@1 = 0.4388`. Pooled across all 85 positions, Stage-1 pairwise accuracy is **`50.0%` (`110/220`)** — literally a coin flip!
2. **Silent `model=None` Bug in Live Runs:** Inspection of `run_track4M_vgs_v25_king_pangaea_capl.py:1028–1035` revealed that live VGS runs called `native_ex.run_probe(...)` **without passing `model=`**, silently triggering the fallback in `fc_value_guided_search.py:1730–1736` (truncated 25T `deity_v4_monotone` score + binary `capital_saved`). We have **never even run** the neural `PureCivFormer` critic inside live VGS Stage-1 pruning!
3. **Rescuing a Capital Does Not Yet Convert to Victory (`cf_causal_50loss_v1`):** Across `N=49` verified losses (`$0.621`), even a cheating tactical replacement (`I3_TACTICAL_SUB`, `cp_leak=42,336`) rescued only `3/40 (7.5%)` capitals and achieved **`0/3 (0.0%)` rescued-to-official-win conversion** (`0/49` win flips across all 4 causal interventions). Policy representation & macro closing competence (VarLen observation + recurrent BPTT + league training) are the primary bottleneck, NOT search depth on a broken critic.

---

## 2. Strict Fog-of-War Search Audit (`scripts/fc_value_guided_search.py`)

Line-by-line audit of both local `scripts/fc_value_guided_search.py` (`1,214` lines) and live `civ5-controller` (`2,764` lines) using `scripts/audit_critic_ranking_and_fow_search.py fow-audit`:

| Severity | Finding Code | Live Controller Lines | Exact Leakage / Integrity Mechanism |
|---|---|---|---|
| **CRITICAL** | `GROUND_TRUTH_SEED_FORK_LEAK` | `1390–1391, 1400` | `NativeRolloutExecutor.build_command()` runs EVERY Stage-1 probe and Stage-2 confirmation rollout on the **exact ground-truth `--seed pos.seed` / `--load-save pos.save_path`** containing every unseen enemy unit, hidden military buildup, unrevealed terrain/barbarians, and rival AI state. Even though `cp_leak == 0` certifies Seat-0's per-step observation tensor has zero C++ leaks, **selecting winning plans via rollouts on the true hidden world is classic determinization / clairvoyant cheating** (strategy fusion). |
| **CRITICAL** | `POLICY_ONLY_RNG_PERTURBATION` | `77, 83, 1305, 1454–1455` | `probe_rng_seeds=(101,)` and `confirm_rng_seeds=(201, 202)` ONLY vary `CIV5_FC_SEED` (Seat-0's action-sampling RNG). World `--seed`, unrevealed map tiles, hidden rival unit positions, and rival AI war-declaration / tactical RNG remain pinned to the single ground-truth realization. "Disjoint confirmation RNG" tests policy sampling repeatability, **not** FoW hidden-state generalization. |
| **HIGH** | `MISSING_BELIEF_RESAMPLING` | `791, 817` | `ValueGuidedBeamSearch` has zero belief-state particle sampling or expectation marginalization over hidden FoW states. |
| **HIGH** | `SILENT_MODEL_NONE_FALLBACK` | `1706, 1726, 2747` | `run_probe()` silently falls back to truncated `deity_v4_monotone` reward when `model is None`, and CLI `--use-value-model` defaults to `False`. |
| **HIGH** | `CLAIRVOYANT_SINGLE_WORLD_SELECTION` | `1886, 1909–1913` | `extract_cf_dpo_pairs_from_search_results()` extracts `(winner, loser)` from single-world ground-truth outcomes. Distilling $\arg\max_a \text{Outcome}(s_{\text{true\_hidden}}, a)$ into $\pi(a \mid o_{\text{FoW}})$ yields Bayes-inconsistent clairvoyant targets (rewarding blind gambles that only work against the specific unseen enemy ambush). |
| **MEDIUM** | `POST_DIVERGENCE_CF_GROUP_POLLUTION` | `2113–2114` | `package_cf_dpo_pairs_to_npz()` assigns a shared `cf_group_id` per 5-turn bucket across **all 0..360 turns** (including pre-fork identical turns and post-fork diverged states 100+ turns later), polluting pairwise DPO gradients with non-comparable states. |

### 2.1 Mandatory FoW-Clean Search Protocol (Required Before Spending Any `$180` Search Dollars)

No search rollout or trajectory distillation may be funded until all 5 invariants below are implemented and unit-tested:

1. **FoW-Consistent Belief/RNG Particle Resampling ($M \ge 4$ particles per candidate):**
   - At fork turn $t_f$ with Seat-0 FoW observation $o_{t_f}$, generate $M \ge 4$ independent hidden-world continuations $\{s^{(1)}, \dots, s^{(M)}\}$ that preserve **only Seat-0's revealed tiles/observed units/known diplomacy** while independently resampling:
     - Rival AI tactical/diplomatic/production RNG seeds (`CIV5_OPPONENT_RNG_SEED`),
     - Unrevealed-tile barbarian/ruin/combat RNG streams, and
     - Hidden rival strategy perturbations (e.g., aggressive vs peaceful rival mix across particles).
   - Stage-1 probes and Stage-2 confirmations MUST use **disjoint sets of hidden-world particle seeds** (never just disjoint `CIV5_FC_SEED`).
2. **Expectation-Marginalized Action Selection (No Clairvoyant Argmax):**
   - Score each candidate macro plan $a$ strictly by its **belief-expected return** minus risk penalty across particles:
     $$\hat{J}_{\text{FoW}}(o_{t_f}, a) = \frac{1}{M}\sum_{m=1}^{M} \left( V(s_{t_f+H}^{(m)}(a)) - \lambda_{\text{risk}} \cdot \hat{r}_{\text{cap}}(s_{t_f+H}^{(m)}(a)) \right) - \lambda_{\text{var}} \cdot \text{Std}_m(V)$$
   - A candidate beats baseline ONLY when it improves expected return across **disjoint confirmation belief particles** (killing moves that only work by exploiting one hidden ambush).
3. **Strict FoW-Only Fork-Window Distillation Targets:**
   - Distill policy targets ONLY from decisions inside the shared fork window $[t_f, t_f + W]$ where competing branches share the identical FoW root $o_{t_f}$ (zero pre-fork or post-divergence 5-turn bucket pollution).
   - Student policy $\pi_\theta(a \mid o_{\text{FoW}})$ NEVER receives privileged state features (`cp_leak == 0` strictly verified).
4. **Explicit Neural Critic Scorer (Zero Silent Fallback):**
   - Replace optional `--use-value-model` with mandatory `--stage1-scorer {neural_critic, heuristic_proxy}` failing loudly if `neural_critic` lacks a verified critic sidecar.
5. **Horizon Ablation (`8T` vs `24T` vs `64T`) Judged Strictly by Unseen-Map Win Lift per Dollar:**
   - Before scaling search, run a controlled 3-horizon ablation (`H = 8`, `H = 24`, `H = 64` turns) distilling each horizon into an identical frozen policy anchor, and evaluate each distilled checkpoint on **untouched T0-to-victory maps** (`Prince / King / Emperor / Deity × Pangaea / Continents / Archipelago`).
   - Selection metric is strictly **`ΔOfficialWin_pp / $`** and **`ΔNonTimeWin_pp / $`** (NOT Stage-1 score or `rollouts_saved_pct`). If `max(H=8, 24, 64)` does not beat pure online RL on `ΔWin / $`, **kill search immediately**.

---

## 3. Provisional `$700` Remaining Budget Allocation & Hard Kill/Reallocate Gates

| # | Allocation Bucket | Provisional Budget | Core Deliverable & Owner Script | Hard Entry Gate | Hard Kill / Reallocate Trigger |
|---|---|---:|---|---|---|
| **1** | **Audits & Diagnostics** | **`$40`** | Critic counterfactual-ranking benchmark (`audit_critic_ranking_and_fow_search.py`), live neural-critic Stage-1 ranking calibration test (`cf_rank_coef > 0`), FoW particle-resampling verification, X-ray milestone audit | Immediate | Stop after `$40`; feeds exact Go/Block verdict into Buckets 2–4 |
| **2** | **Entity Representation (`VarLen 64..192`)** | **`$80`** | Arms **A** (`L=64, BPTT=1`) & **B** (`VarLen 64..192, BPTT=1`) via `scripts/run_arch_factorial_2x2.py` from frozen `DEV_ANCHOR` (`s22_pi0001.cvfc`) | `v26_varlen` C++ parity (`cp_leak = 0`) verified | Kill VarLen if `obs_main_effect(win_lift_pp_per_usd) <= 0` or GPU wall-time overhead wipes out per-dollar win lift; reallocate remaining `$` to BPTT + Scale Winner |
| **3** | **Recurrent Memory (`BPTT=8/16/32`)** | **`$100`** | Arms **C** (`L=64, BPTT=8`) & **D** (`VarLen 64..192, BPTT=8`) via `scripts/run_arch_factorial_2x2.py` (+ `BPTT=16/32` sweep only if `BPTT=8` shows positive main effect!) | Equal sample budget + identical frozen `DEV_ANCHOR` SHA-256 across all 4 arms | Kill BPTT if `bptt_main_effect(win_lift_pp_per_usd) <= 0` and held-out `val_EV` gain `< +0.03`; reallocate unspent `$` to winning architecture + League |
| **4** | **FoW-Safe Search & Trajectory Distillation** | **`$180`** | Gate S0 Critic Calibration (`$20`) -> FoW-Clean Belief-Resampled Horizon Ablation `8T / 24T / 64T` (`$60`) -> Search–Learn–Search distillation waves (`$100`) | **STRICT GATE S0:** `pairwise_acc >= 0.62`, `NDCG@1 >= 0.70`, `within_pos_delta_spearman >= 0.25`, `fow_clean == True`, `val_cf_rank_loss != null` | **HARD KILL:** If Gate S0 fails after `$20` critic calibration fix, OR if `8T/24T/64T` ablation yields `ΔWin_pp/$ <= online_RL_pp/$`, **spend `$0` more on search** and reallocate the full remaining `$100–$160` to Bucket 5 (Scale Winner + AlphaStar League)! |
| **5** | **Scale Winner + Specialist League** | **`$180`** | Scale the 2×2 factorial winner (+ search distillation ONLY if Bucket 4 passed) inside the AlphaStar Specialist Training League (§5) across all 4 difficulties & 3 map scripts | Winning architecture certified on untouched virgin T0 panel with `cp_leak = 0` | Stop scaling if 2 consecutive league waves show `< +1.0 pp` unseen-map win lift or any Prince/Archipelago regression `> 3 pp` |
| **6** | **Independent Virgin & Pre-Sealed Evals** | **`$70`** | Untouched T0-to-victory panels (`4 diffs × 3 maps`, Holm-Bonferroni CIs, X-ray NC/Edu/K/D, `cp_leak = 0`) + final sealed `900001..900036` readiness gate (ONLY once dev Deity `> 55%`) | Frozen candidate checkpoints only (never tune on eval panel) | Strictly reserved for independent verification; never cannibalized for training |
| **7** | **Reserve & False-Negative Audit** | **`$50`** | Contingency for Spot preemptions, false-negative re-checks of borderline rejected arms, or extra seeds on close winner pairs | Triggered only on statistical ambiguity (`p in [0.03, 0.15]`) or infra recovery | Unspent reserve returns as savings |
| | **TOTAL** | **`$700`** | | | |

---

## 4. FoW-Safe Search–Learn–Search Loop (Gated Architecture)

```
┌─────────────────────────────────────────────────────────────────────────┐
│  GATE S0 (Prerequisite — $20 max inside Bucket 1/4)                     │
│  Train critic with active cf_rank_coef > 0 + win-calibrated targets.    │
│  Evaluate on held-out forks with `audit_critic_ranking_and_fow_search`: │
│    ✓ pairwise_acc (beams+base) >= 0.62    ✓ NDCG@1 >= 0.70              │
│    ✓ within_pos Δ Spearman     >= 0.25    ✓ fow_clean == True           │
│  If FAIL -> ABORT SEARCH, reallocate $160 to Bucket 5 (League RL).      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ PASS
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: HORIZON ABLATION (8T vs 24T vs 64T — $60 cap)                 │
│  • Resample M >= 4 FoW-consistent belief particles per fork             │
│  • Score plans by belief-expected critic value (Stage 1 -> Stage 2)     │
│  • Distill ONLY fork-window [t_f, t_f + W] winning actions into copy    │
│    of frozen winner checkpoint                                          │
│  • Measure UNSEEN-MAP T0-to-victory `ΔOfficialWin / $` & `ΔNonTime / $` │
│  If best horizon <= pure online RL `ΔWin / $` -> KILL SEARCH!           │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ PASS (winning horizon H* in {8, 24, 64})
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: ITERATIVE SEARCH–LEARN–SEARCH ($100 cap)                      │
│  For k = 1 .. K:                                                        │
│    1. Harvest losing/stalling states from current policy pi_k           │
│    2. Run FoW-clean H*-turn belief-resampled search (pi_k + V_k)        │
│    3. Distill improved fork-window policy + update V_{k+1} on outcomes  │
│    4. Verify pi_{k+1} on fresh untouched virgin T0 panel (cp_leak = 0)  │
│    5. Promote ONLY on paired Holm-Bonferroni pass; else stop & keep pi_k│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. AlphaStar-Style Specialist Training League (Pure-Neural `.cvfc` Output)

To fix the two core failure modes exposed by our audits — (a) **King/Emperor/Deity Pangaea early capital collapse** (`23/25` losses in `cf_causal_50loss_v1`) and (b) **`0.0%` rescued-to-official-win conversion** — we train our winning architecture inside an **AlphaStar-style population league** during RL (Bucket 5).

### 5.1 League Populations (Training-Time Only)

| Population | Role & Reward Shaping / Curriculum Focus | Matchmaking Target | Kept in Final `.cvfc`? |
|---|---|---|---|
| **1. Main Policy ($\pi_{\text{main}}$)** | Generalist `PureCivFormer` trained with pure victory-first objective (`deity_v4_monotone` + non-time victory bonus) across all maps & difficulties | PFSP mixture of **all** league populations + native BNW AI | **YES — this single pure-neural `.cvfc` IS the sole deployed model** |
| **2. Aggressive Military Exploiter ($\pi_{\text{mil}}$)** | High early-aggression / classical-medieval timing-attack specialist trained specifically to **beat $\pi_{\text{main}}$** on Pangaea/Continents by exploiting greedy undefended openings & weak tactical formations | Primarily targets current $\pi_{\text{main}}$ + recent historical snapshots | Training opponent only (discarded at deploy) |
| **3. Economic Specialist ($\pi_{\text{econ}}$)** | Trained for solvent rapid expansion (4–6 cities, zero bankruptcy, max GPT/trade routes/production snowball) to expose passive/bankrupt midgame lines | Plays vs $\pi_{\text{main}}$ & native King/Emperor/Deity AI; also supplies clean macro trajectories for auxiliary distillation if needed | Training opponent only (discarded at deploy) |
| **4. Science Specialist ($\pi_{\text{sci}}$)** | Trained specifically for fast National College (`<T90`), Education (`<T125`), Plastics (`<T200`), Apollo & Spaceship completion — directly attacking the `0%` post-survival win-conversion gap | Plays vs $\pi_{\text{main}}$ & native AI; forces $\pi_{\text{main}}$ to either out-tech or disrupt fast science closers | Training opponent only (discarded at deploy) |
| **5. Historical Checkpoints ($\{\pi_{\text{main}}^{(t_1)}, \dots, \pi_{\text{main}}^{(t_k)}\}$)** | Frozen snapshots of $\pi_{\text{main}}$ archived every 2 league iterations (including frozen `DEV_ANCHOR`) | Prevents cyclic forgetting & guarantees monotonic Elo / Prince-Archipelago retention | Training opponent only |
| **6. Native BNW AI Opponents (King / Emperor / Deity)** | Unmodified vanilla C++ Civ V: BNW AI seats (strictly `HANDICAP_PRINCE` for Seat 0; opponent handicap via `CIV5_NN_OPPONENT_HANDICAP`) | Always **$\ge 50\%$** of Main Policy training seats so self-play never drifts away from native Deity BNW dynamics | Evaluation & training anchor |

### 5.2 Prioritized Fictitious Self-Play (PFSP) Matchmaking & Payoff Tracking

- Maintain an empirical win-rate payoff matrix $W(\pi_{\text{main}}, j) \in [0, 1]$ against every league opponent $j$ (smoothed with Beta(1, 1) prior).
- Sample non-native league opponent seats proportional to PFSP hardness:
  $$P(j) \propto f\!\big(W(\pi_{\text{main}}, j)\big), \qquad f(x) = (1 - x)^p \quad (p = 2.0)$$
  for the Main Policy against exploiters/specialists, and variance-focused $f_{\text{var}}(x) = x(1 - x)$ against Historical Checkpoints.
- **Native-Transfer Anchor Rule:** At every iteration, $\ge 50\%$ of episodes pit $\pi_{\text{main}}$ against **100% unmodified native BNW opponents** (Prince/King/Emperor/Deity × Pangaea/Continents/Archipelago) so every league gain transfers directly to the official `DEITY_CERTIFIED` benchmark.
- **Exploiter Reset Rule:** Reset $\pi_{\text{mil}}$ from $\pi_{\text{main}}$ whenever $\pi_{\text{main}}$ beats $\pi_{\text{mil}}$ $> 70\%$ over 30 games so the exploiter continuously discovers *new* defensive vulnerabilities.

### 5.3 Non-Negotiable Zero-Script / Pure-Neural Deployment Invariant

1. **Zero Scripts in Production:** No tactical sub-scripts (`I3_TACTICAL_SUB`), no hardcoded build orders, no specialist routing switches, and no test-time search cheats exist in the final `.cvfc`.
2. **Single Pure-Neural `.cvfc`:** Deployment exports ONLY $\pi_{\text{main}}$ as a standard `.cvfc` binary verified with `cp_leak == 0`, `CIV5_FC_STRICT_AUDIT=1`, and `HANDICAP_PRINCE` for Seat 0.
3. **Independent Verification:** Every promotion requires passing untouched virgin T0-to-victory evaluation (reporting Official Non-Time Win %, Official Time Win %, Capital Survival %, X-ray NC/Edu/K/D milestones, and `ΔWin / $`) before ever touching the sealed `900001..900036` benchmark panel.

---

## 6. Reproducible Commands

```bash
# 1. Audit any VGS/CF artifact dirs + FoW source + RL critic metrics:
python3.12 scripts/audit_critic_ranking_and_fow_search.py full-audit \
  --vgs-dirs runs/track4M_vgs_v25_king_pangaea_capl runs/track4L_vgs_v25_s16mv3 \
  --source scripts/fc_value_guided_search.py \
  --rl-metrics runs/online_rl/s22c_v25_2_vwin20_ppo/iter_0002/metrics.json \
  --out-json runs/audits/critic_fow_audit.json \
  --out-md runs/audits/critic_fow_audit.md

# 2. Dry-run the budget-matched 2x2 architecture factorial (zero VMs):
python3.12 scripts/run_arch_factorial_2x2.py \
  --dry-run \
  --bptt-steps 8 \
  --sample-budget-decisions 360000 \
  --out-dir runs/arch_factorial_2x2_dryrun

# 3. Run full Track 3 unit tests:
python3.12 -m pytest -q tests/test_arch_factorial_2x2.py
```
