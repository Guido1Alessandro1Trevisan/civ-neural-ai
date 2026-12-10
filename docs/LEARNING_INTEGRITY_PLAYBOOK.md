# CivRL Learning Integrity & Methodology Playbook

**Single source of truth for preventing wasted compute and driving real win-rate progress.** Every coding or ML agent MUST follow this playbook before changing rewards, sampling, serialization, GAE, PPO, or launching any multi-VM training wave.

> **Core Principle:** Measure **learning effectiveness per dollar**, not computational activity. High GPU utilization, thousands of games/hour, and high critic `val_ev` on shaped targets prove nothing if the learning signal is broken, delayed, subsampled, or misaligned with winning.

---

## 1. The 5 Critical Failure Modes We Already Hit (Never Repeat)

On 2026-12-09, 8 hours (~$45, 35 PPO updates) produced `0/36` King wins despite healthy GPU usage and `val_ev = +0.735`. Every failure below is now permanently guarded by `scripts/fc_learning_integrity_gate.py` and mutation-tested in `tests/test_learning_integrity_mutations.py`:

| Failure Mode | What Went Wrong | Permanent Structural Fix | Mutation Test Guard |
| --- | --- | --- | --- |
| **Silent `.fct1` Space drop** | Fixed `L=64`/`int8` parser silently returned `ss_parts_added=0` on `v26_varlen` (`64/96/128/192`, `int16`). | Dynamic varlen decoding in `fc_eval.py`, `fc_online_actor_worker.py`, `fc_backwards_curriculum.py`. | `L64/96/128/192` + `L192 cand_ptr>=160` mutation -> REJECTED. |
| **88% tactical discard** | `unit_keep_prob=0.12` dropped 88% of unit orders with no war/siege override (`cap_lost=28/36`). | `v26_space_conv_r6` retains `unit_keep_prob=1.0` unconditionally + causal war/threat `micro=1.0`. | `unit_keep_prob=0.12` mutation -> REJECTED. |
| **Delayed capture penalty** | Capital-loss penalty landed on `end_turn` (up to 180 turns late; `~12%` left after GAE decay). | R6 applies `-0.36` on exact `cap_loss_turn` and `-0.04` on exact city-drop turns (`sum_err=0`). | Moving penalty `T90 -> T260` mutation -> REJECTED. |
| **Shaping outscoring wins** | Non-winning science/survival shaping + post-cap-loss zombie milestones outscored discounted wins. | R6 gates milestones on capital intact + guarantees **discounted `G_0(T320 win) > G_0(any loss)`** at `gamma=0.9985`. | Shaping inflation & zombie milestone mutations -> REJECTED. |
| **Corrupted truncation** | Decision-cap merger split episodes mid-game and forced `done[-1]=True`, zeroing future value. | `merge_and_validate_npz_shards` cuts strictly on complete episode boundaries (`false_terminals=0`). | Forced mid-game `done=True` mutation -> REJECTED. |

---

## 2. Mandatory 5-Gate Pipeline (Gate 0 -> Gate 4)

Never scale across the full Spot fleet until earlier gates pass on the exact build/config hash:

1. **Gate 0 — Engine, Fairness & Serialization (`1–3 min`):**
   - `python3 scripts/fc_referee_audit.py --check-ceilings` (strict FoW `cp_leak=0`, zero BNW rule drift, exit code `2` on violation).
   - Bit-exact OFF parity + varlen `L=64/96/128/192` build verification (`scripts/build_and_verify_v26_varlen.py`).
   - Verify C++ policy changes never weaken opponents or alter BNW rules — only legal FoW policy features/candidate scoring.
2. **Gate 1 — Learning Integrity & Mutation Gate (`< 5 sec`, runs automatically inside `fc_online_rl.py run`):**
   ```bash
   python3 scripts/fc_learning_integrity_gate.py --json
   pytest tests/test_learning_integrity_mutations.py tests/test_rl_learning_fixes.py -q
   ```
   - Verifies end-to-end varlen Space reachability, independent FP64 textbook GAE parity (`max_diff < 1e-5`, zero cross-episode leakage), discounted `G_0` win dominance, capture-turn penalty timing, and strictly causal tactical retention.
   - **Mutation rule:** Whenever a new RL/data/parser bug is discovered, add a deliberate monkeypatch mutation to `tests/test_learning_integrity_mutations.py` proving Gate 1 rejects that exact failure before launching the next wave.
3. **Gate 2 — Live Production Canary (`Iter 1`, `5–10 min`):**
   - Validate Iter 1's actual live production batch with `fc_learning_integrity_gate.py --batch-summary` (and the automatic live Signal-Health Guard inside `fc_online_rl.py`).
   - Hard pass bar: `false_terminal_flags == 0`, `unit_order_row_share >= 0.15`, `cap_loss_on_capture_turn_frac >= 0.95` (R6), `missing_expected_reward_events == 0`, and no `> 2x` long-game (`t_ge_250` vs `t_lt_150`) stale-drop bias. Quarantine immediately if any fail.
4. **Gate 3 — Behavioral Improvement Screen (`36 seeds`, `12/12/12` balanced maps):**
   - Compare candidate vs frozen parent on matched untouched development seeds (`Pangaea / Continents / Archipelago`).
   - Primary readouts: **official wins gained/lost**, **capital-loss rate & median `cap_loss_turn`**, **`loss_cause` breakdown**, and verified Space funnel (`rocketry -> apollo -> ss_parts_added -> launch`).
5. **Gate 4 — Full-Fleet Scaling & Continuous Monitoring:**
   - Run full Spot CPU streaming fleet + warm GPU learner with continuous per-batch signal guards, `--keep-last-batches 1`, and hard `$0/hr` teardown on exit.

---

## 3. Mathematical Non-Negotiables (Rewards, Sampling, GAE)

1. **Discounted Return Dominance & Potential-Based Shaping:**
   - Never judge reward alignment by raw totals alone — at `gamma = 0.9985`, a Turn-330 win is discounted by `gamma^330 ≈ 0.61`. Always prove `G_0(win) = sum(gamma^t * r_t)` strictly dominates the richest possible losing trajectory.
   - Use potential-based intermediate shaping `r'_t = r_t + gamma * Phi(s_{t+1}) - Phi(s_t)` with `Phi(s_terminal) = 0` (Ng, Harada & Russell, 1999) so shaping telescopes and cannot distort the optimal winning policy.
2. **Strictly Causal Sampling (Zero Outcome-Dependent Bias):**
   - Never condition decision retention on future outcomes (e.g., never "keep rows within 25 turns before `cap_loss_turn`"). Retention may depend **only** on unconditional probabilities or causally observable state at decision time `t` (e.g., visible war/threat flags in the current FoW world frame).
3. **Exact Termination vs. Truncation Handling:**
   - Never mark a mid-game cap-truncated trajectory as `done=True`. Either cut strictly on complete episode boundaries, or separate `terminated` (zero bootstrap) from `truncated` (bootstrap with `V(s_{t+1})`, reset GAE trace so advantages never cross into the next episode).
4. **Episode-Level Victory Calibration (Not Shaped-Return `val_ev` Alone):**
   - Shaped-return `val_ev` can exceed `+0.70` on a `0%` win-rate policy. Always track **episode-weighted pure-victory Brier** on unseen completed games alongside per-subsystem top-1 action flip rates and gradient norms.

---

## 4. Primary Learning-Health Dashboard & Statistical Evaluation Ladder

**Primary metrics (check FIRST on every wave):**
- `unit_order_row_share` (target `>= 15%`; wartime retention `100%`)
- `cap_loss_on_capture_turn_frac` (target `100%` under R6)
- `false_terminal_flags` (must be `0`)
- `reward_component_means` (`win_bonus` vs `shaping_total` vs `cap_loss_event` vs `space_shaping`)
- `stale_dropped_by_turn` (`t_lt_150`, `t_150_249`, `t_ge_250` — watch for slow-game drop bias)
- Per-subsystem effective samples, policy entropy, KL, top-1 flip rate, and gradient norms
- Episode-weighted pure-victory Brier & 36-seed `cap_lost` / `loss_cause` breakdown

**Secondary metrics (never sufficient alone):** GPU %, games/min, shaped `val_ev`, accepted-update count.

**Statistical Evaluation Hierarchy (paired seeds, 95% Wilson CI):**
| Tier | Games (`12/12/12` balanced) | Purpose |
| --- | --- | --- |
| **Smoke test** | `9` | Catch catastrophic regressions only (at 8% true WR, `P(0/9) = 47.2%`!) |
| **Development screen** | `36` | Primary wave-to-wave decision metric (`P(0/36) = 5.0%` at 8% WR) |
| **Candidate comparison** | `100–200` | Confirm real win-rate jumps before champion promotion |
| **Official promotion** | Second untouched panel / `36` sealed Deity (`900001..900036`) | Sealed Deity stays strictly untouched until dev Deity `> 55%` |

---

## 5. Autonomous Methodology Loop & Permanent Agent Council Audit Lenses

Between waves, the autonomous lab must **diagnose and upgrade methodology**, never blindly loop identical PPO runs:

1. **Diagnose the #1 Bottleneck from the 36-Seed Loss Table:**
   - If `military_collapse + early_cap_fall` dominates (e.g. `25/36`) -> prioritize causal combat data, Stage O Early Defense reverse curriculum (`fc_backwards_curriculum.py`), and FoW-legal military-strength/threat observations.
   - If `space_stall` dominates among capital survivors -> prioritize Stage E Endgame Space reverse curriculum (`T210..250 -> T320`) and verified Rocketry -> Apollo -> SS delivery telemetry.
   - Keep a **mixed training distribution** (e.g., Turn-0 integration + Stage O Defense + Stage E Endgame + macro) and shift allocation toward the measured bottleneck.
2. **Convene the Agent Council (`claude` + `codex` in parallel) Across 5 Fixed Audit Lenses:**
   - **Engine:** FoW `cp_leak=0`, vanilla BNW rule parity, candidate pruning vs policy ranking.
   - **Data & Serialization:** `.fct1` varlen decoding, subsystem retention, policy lag by game length, actor-to-learner reconciliation.
   - **RL Math:** Discounted return dominance, event-timed credit assignment, GAE/truncation parity, per-subsystem gradients & flip rates, BPTT horizon.
   - **Behavioral Loss Anatomy:** Exact failure turn/cause on the 36-seed panel (defense vs economy vs Space conversion).
   - **Statistical Validity:** Paired wins gained/lost, Wilson CIs, untouched confirmation panels, zero cherry-picking.

### 5.3 Automatic Behavioral Anomaly Triggers

Whenever ANY of the 5 concrete behavioral or systems anomalies below fires on a live wave or 36-seed screen, **stop scaling immediately** and trigger an **automatic 2-prong C++ Engine + RL Math Agent Council audit** (`claude` + `codex` inspecting both `cpp/policy/*.h` and Python RL/reward/streaming/curriculum code in parallel), followed by adding a **permanent regression & mutation test** in `tests/test_learning_integrity_mutations.py` and `tests/test_rl_learning_fixes.py` before resuming training:

| Trigger | Concrete Threshold | Typical Root Cause | Mandatory Response |
| --- | --- | --- | --- |
| **1. Map-specific collapse** | Loss / `cap_lost` rate `>= 75%` on one map type while another map type is `<= 50%` (e.g., Pangaea/Continents vs Archipelago) | Map-type combat/defense/diplomacy mismatch, skewed map-balanced sampling, or C++ tactical/candidate pruning defect | Run 2-prong C++ + RL Math Council audit -> fix root cause -> add permanent mutation/regression test |
| **2. Funnel cliff** | `ss_parts_picked >= 6` (or `ssP >= 6`) while confirmed `ss_parts_added == 0` (`ssA == 0`) | Broken endgame Spaceship routing/delivery (`verb 57`/`59`), C++ GP candidate mask bug, or `.fct1` varlen parser drop | Run 2-prong C++ + RL Math Council audit -> fix root cause -> add permanent mutation/regression test |
| **3. Economy drift** | Mean `bankrupt_turns` drifts `>= +15T` above baseline (`+15T bkr`) or worsens across consecutive iterations | Weakened bankruptcy deterrence in reward/step penalties, kill-switch rollback bypass, or C++ gold/maintenance leak | Run 2-prong C++ + RL Math Council audit -> fix root cause -> add permanent mutation/regression test |
| **4. Zero-win streak** | `>= 4` consecutive online RL iterations/waves with `0` official wins on target difficulty | Advantage/GRPO inversion, reward-dominance violation, stale-policy or plan-PG clipping bug, or C++ endgame stall | Run 2-prong C++ + RL Math Council audit -> fix root cause -> add permanent mutation/regression test |
| **5. Infra friction** | Any worker/controller disk leak (`ENOSPC`), unpruned stale chunks under backpressure, streaming non-rollback loop, or repeated Spot/SSH pull stalls | Missing worker-side stale-chunk/byte-cap pruning, controller backpressure loop `break`, or hot-reload revert desync | Run 2-prong C++ + RL Math Council audit -> fix root cause -> add permanent mutation/regression test |

### 5.4 Permanent Council Seat 3 — `Methodology & RL Research Auditor`

Alongside Engine/C++ (Seat 1) and RL Math/Systems (Seat 2), **Permanent Council Seat 3 — `Methodology & RL Research Auditor`** convenes automatically whenever ANY of the following 4 triggers fires:

1. **Two consecutive flat waves:** 2 consecutive waves lift primary win rate by `< +5pp`.
2. **Rollback circuit breaker:** A training wave halts on the rollback circuit breaker.
3. **Shaping cap saturation:** `shaping_cap_saturation_frac > 0.25` (`> 25%` of evaluated games hit the K/D cap `abs(kd_net) >= 12`, bankruptcy saturation `bankrupt_turns >= 125`, or science cap `t200_sci >= 280`).
4. **Low shaping rank AUC:** `shaping_vs_outcome_auc < 0.65` (or `shaping_vs_survival_auc < 0.65` when survival separates).

**Mandatory Protocol (all 3 steps required before launching the next wave):**
1. **Online RL Literature Search:** Search current RL literature online (`PBRS` potential-based shaping, `RUDDER` return decomposition, `OpenAI Five` reward annealing, `AlphaStar` relative metrics & league self-play, `GRPO/CISPO` clipped importance ratios) for proven fixes to the observed failure mode.
2. **36-Seed Reward-Quality Audit:** Audit exact Mann-Whitney rank AUC of episode shaping/proxy score vs. `official_win` (`shaping_vs_outcome_auc`) and vs. capital survival (`shaping_vs_survival_auc`), plus cap-saturation rates, on the latest 36-seed games.
3. **Single Falsifiable Hypothesis:** Output **1 concrete falsifiable hypothesis** structured as paired `control` vs. `treatment`, strictly budget-capped, and judged on **36 matched seeds** (recorded in `runs/EXPERIMENT_LEDGER.jsonl` and `experiments/hypotheses.jsonl`).

### 5.5 Structured Experiment Ledger (`runs/EXPERIMENT_LEDGER.jsonl`) & Automatic Post-Wave Bottleneck Routing

Every completed sealed or dev-panel evaluation in `scripts/fc_eval_fleet.py` runs `fc_eval.compute_reward_quality_and_routing`, embeds `reward_quality_and_routing` inside `eval_summary.json`, prints a 1-line `[eval_routing]` summary, and appends 1 compact JSONL record to **`runs/EXPERIMENT_LEDGER.jsonl`** (via atomic/locked `fc_eval.append_experiment_ledger`).

**Automatic Post-Wave Bottleneck Routing (evaluated in priority order):**

| Condition | Routed Track (`recommended_track`) | Action |
| --- | --- | --- |
| `shaping_cap_saturation_frac > 0.25` OR `shaping_vs_outcome_auc < 0.65` OR `2 consecutive flat waves` (or rollback circuit breaker) | `methodology_research_audit` | Stop scaling; convene **Permanent Council Seat 3** (§5.4) and run 1 falsifiable 36-seed `control` vs `treatment` test. |
| `combat_kd_mean < 0.60` OR `pangaea_cap_lost_frac >= 0.75` | `tactical_combat` | Prioritize Stage O Early Defense / combat K/D retention & FoW-legal tactical defense fixes before endgame tuning. |
| `apollo_count > 0` AND `ss_parts_added / max(1, apollo_count) < 0.50` | `endgame_conversion` | Prioritize Stage E Endgame Space reverse curriculum (`T210..250 -> T320`) and verified Apollo -> SS delivery conversion. |
| None of the above triggered | `scale_up` | Learning signal, combat survival, and Space conversion are healthy; proceed with full-fleet scaling. |

---

## 6. Mandatory 4-Division Independent Verification & Rotating Audit Standard

Every training/eval wave MUST execute independent verification **automatically — never wait for the owner to ask**. Single-pass code review and self-authored unit tests are insufficient; every wave triggers rotating deep audits across four independent divisions:

| Division | Scope & Independent Oracle | Mandatory Executable Check |
| --- | --- | --- |
| **1. RL Math & Differential Oracle** | Independent first-principles PyTorch reference checks: analytical vs. central finite-difference PPO gradients across `behavior_temp in (0.15, 0.25, 0.35)` (zero `1/T` distortion), multi-episode truncated + terminal turn-discounted GAE parity, strategic-head gradient share under 65% `SUB_UNIT_ORDER` dominance, and exact R6 `[v_win_min, v_win_max]` coverage without HL-Gauss clipping. | `pytest tests/test_rl_differential_oracle.py -q` |
| **2. Action-Space & Observation/Cache ON-Mode Oracle** | Structural + live `.fct1` ON-mode invariants over `cpp/policy/*.h`: Siege `MISSION_SET_UP_FOR_RANGED_ATTACK` exposure, zero unreachable ring-2/3 `ACT_MOVE` emissions (`bestRem < 0` / `bestTargetRem < 0`), full mid-turn `WorldEncodeCache` refresh hook coverage (combat moves, upgrades, insta-heal, pillage, purchases), `TruncateCandidatesByPriority` protection of victory projects/SS parts, civilian non-combat exclusion from adjacent melee threats (`e.isCombat && !e.isEmbarked`), and pure-neural purity (zero `freeAluminum` strategic production/purchase lockouts or `2.0x` Capital recall heuristics). | `pytest tests/test_fc_on_mode_invariants.py -q` (plus `CIV5_ON_MODE_FCT1_PATH=...` on binary ON-mode smoke traces) |
| **3. Reward & Credit Assignment** | Discounted `G_0` win dominance at `gamma=0.9985`, exact capture/city/Space event timing, zero zombie milestones, mutation rejection, and 36-seed shaping-vs-outcome AUC + cap-saturation audit. | `python3 scripts/fc_learning_integrity_gate.py --json` + `pytest tests/test_learning_integrity_mutations.py tests/test_experiment_ledger_and_reward_audit.py -q` |
| **4. Infrastructure Throughput & Capacity** | Full Spot CPU streaming saturation, controller/worker disk floors (`>= 40GB` free, `1.5x` backpressure cap), zero pre-update kill-switch traps, `accepted_updates >= 1` on iter 1, and hard `$0/hr` teardown (`0 RUNNING`, `0 STOPPING`). | Live Gate 2 Iter-1 canary + `pytest tests/test_rl_learning_fixes.py -q` |

### 6.1 Rotating Deep Audit Cadence (Zero-Prompt Trigger)

- Every wave runs **all 4 executable gates** pre-launch, AND assigns **one primary deep-audit division on a strict rotation (`Wave N mod 4`)** for adversarial code/trace inspection (plus any division flagged by a §5.3/§5.4 anomaly trigger).
- Any bug uncovered by a division MUST receive a permanent differential or structural regression test in that division's suite before the next wave launches.

### 6.2 Strict 5-Stage Verification Claim Discipline

Every handoff, wave report, and owner update MUST explicitly distinguish the verification stage of every change — never blur implementation with empirical proof:

1. **Proposed** — Hypothesis or design formulated; not yet in code.
2. **Implemented** — Code/config written locally; not yet proven by tests.
3. **Tested** — Local static, differential, and mutation suites pass (`Gate 0 + Gate 1`).
4. **Deployed** — Built/synced to live cloud workers/learners and verified running end-to-end (`Gate 2` Iter-1 canary).
5. **Empirically Verified** — Demonstrated on matched 36-seed (or larger) evaluation panel with improved primary outcome metrics (`Gate 3+`).

### 6.3 Mandatory Scientific Memory Registry (`runs/scientific_registry.db`)

All institutional memory MUST be recorded in **`runs/scientific_registry.db`** via **`scripts/fc_lab_memory.py`** (alongside `runs/EXPERIMENT_LEDGER.jsonl`):

- **Every wave/eval experiment** → `record_experiment(...)` (or `python3 scripts/fc_lab_memory.py --import-ledger runs/EXPERIMENT_LEDGER.jsonl`) with checkpoint, SHAs, cost, `win_rate_pct`, `cap_lost_frac`, `combat_kd`, `apollo_count`, `ss_parts_added`, and verdict.
- **Every confirmed bug** → `record_bug(...)` with `category`, `severity`, `root_cause`, `reproducer`, permanent `regression_test` path, `status`, and `fixed_sha`. Seed baseline institutional history on a fresh checkout via `python3 scripts/fc_lab_memory.py --seed-known-bugs`.
- **Every falsifiable hypothesis** → `record_hypothesis(...)` with `program`, `statement`, `discriminating_experiment`, `status`, and empirical `evidence`.
- Check `python3 scripts/fc_lab_memory.py --summary` before designing a new wave so previously fixed bugs and falsified hypotheses are never repeated.



