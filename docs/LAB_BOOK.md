# CivRL Laboratory Book (`docs/LAB_BOOK.md`)

> **Single canonical human-readable research notebook for CivRL.**
> Every Cloud Research Director cycle and both cross-model Councils MUST read this file before proposing experiments, and append concise, empirically grounded entries (tagged **Proposed / Tested / Empirically Verified / Falsified**) after every completed wave, paradigm test, or major bug discovery — then commit & push to `main`.
>
> **Core Rule (Progress Self-Awareness):** Accepted PPO updates, passing tests, and fixed bugs are *engineering prerequisites*, **never** playing-strength progress. Playing-strength progress is measured ONLY by verified lift on unseen King → Emperor → Deity evaluation seeds (keeping sealed `900001..900036` untouched until promotion).

---

## 1. Honest Playing-Strength Trajectory (Baseline → Present)

| Wave / Milestone | Date (UTC) | Method / Change | Eval Panel | Official King Wins | Cap Lost | Pooled K/D | Apollo / SS Delivered | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wave 8 Baseline | 2026-12-10 | Wave 8 engine (`w7pi05`) | 36 dev | `0/36 (0.0%)` | `69.4%` | `0.525` | `9` / `4` | `NO-PROMOTE` |
| Wave 9 Pre-Train | 2026-12-10 | Wave 9 C++ threat/queue unlock (`w7pi05`) | 36 dev | `0/36 (0.0%)` | `58.3%` | `0.506` | `9` / `0` | `NO-PROMOTE` |
| Wave 9A (`bptt=1`) | 2026-12-10 | Turn-0 PPO (secretly `72%` Prince flooded) | 36 dev | `0/36 (0.0%)` | `69.4%` | `0.544` | `5` / `0` | `NO-PROMOTE` |
| Wave 9B (`bptt=8`) | 2026-12-10 | Turn-0 PPO (secretly `83%` Prince flooded) | 36 dev | `0/36 (0.0%)` | `86.1%` | `0.563` | `2` / `5` | `NO-PROMOTE` |
| Wave 10A (`bptt=8`) | 2026-12-10 | Turn-0 PPO (`79%` Prince flooded) | 36 dev | `1/36 (2.78%)` | `80.6%` | `0.522` | `6` / `9` | `NO-PROMOTE` |
| Wave 11A/B | 2026-12-10 | Turn-0 + Bug #18 `diffquota` + Bug #19 `M_t` fix | 36 dev | `0/36 (0.0%)` | `75–81%` | `0.534` | `4–7` / `8–10` | `NO-PROMOTE` |
| **Wave 12A (`bptt=8`)** | 2026-12-10 | Turn-0 + Bug #23 Entropy Ratchet fix | **72 fresh** + 36 dev | **`3/72 (4.17%)`** + `1/36` | `66.7%` | `0.490` | **`17` / `25`** | `NO-PROMOTE` |
| Wave 12B (`bptt=1`) | 2026-12-10 | Turn-0 + Bug #23 Entropy Ratchet fix | 72 fresh + 36 dev | `0/72` + `1/36` | `66.7–73.6%` | **`0.596`** | `16` / `9` | `NO-PROMOTE` |
| Wave 13A Control | 2026-12-10 | Clean Wave 13 C++ (`FCST`), `0%` siege bank | 72 fresh + 36 dev | `2/72 (2.78%)` + `0/36` | `66.7–72.2%` | `0.533` | `15` / `0` | `NO-PROMOTE` |
| Wave 13B (`35%` siege) | 2026-12-10 | Causal 40T siege bank `35%`, `lr=1e-5` (`14/14` accepted) | 72 fresh | `1/72 (1.39%)` | `69.4%` | `0.533` | `19` / `16` | `NO-PROMOTE` |
| Wave 13C (`50%` siege + `2x lr`) | 2026-12-10 | Causal 40T siege bank `50%`, `lr=2e-5` (`14/14` accepted) | 72 fresh | `1/72 (1.39%)` | `76.4%` | `0.586` | `10` / `13` | `NO-PROMOTE` |
| Stage-1 Tactical EI Search (40T siege saves, not full games) | 2026-12-10 | FoW-legal best-of-16 sampling from `w7pi05` on 50 King siege saves | 50 train saves | n/a (40T) | greedy `40.0%` -> best-of-16 `26.0%` | greedy `0.525` -> best-of-16 `0.764` | n/a | `FALSIFIED` (search stage) |
| H10 Built-in Teacher Upper Bound (not an official panel) | 2026-12-10 | Same seat, 3 controllers: `w7pi05` greedy / `w7pi05` + built-in TacticalAI unit orders / built-in AI whole seat (Prince seat vs King AIs) | 36 Turn-0 King seeds `8600001..8600036` | `0/36` / `0/36` / `0/36` | `72.2%` / `61.1%` / `75.0%` | `0.586` / `0.802` / `0.656` | `11`/`5`, `7`/`0`, `5`/`0` | `PARTIAL` (K/D lift from built-in unit orders; no win or significant capital lift) |

**Current Self-Awareness Status:** **STAGNATION ALARM ACTIVE** — `0` promotions across Waves 8–13C (`0–4.17%` fresh King wins, `~67%` capital loss, `0.49–0.60` K/D). Do **not** spend further budget on minor Turn-0 PPO hyperparameter variations; test paradigm shifts (Tactical Capacity Diagnostic → FoW-legal Expert Iteration / Distillation → Short-Horizon Competency Ladder).

---

## 2. Empirically Verified Discoveries (What Actually Worked)

- **Lossless Batch Compression (`ZIP_DEFLATED compresslevel=1`, Wave 8):** Cut batch `.npz` from `5.8 GB → ~105 MB` (`53–57×`), eliminated controller disk crashes, and cut I/O overhead drastically (free-lunch speedup).
- **Dual-Anchor `SUB 12` Lock (`dual_anchor_sub12_coef=0.40, sub1_peace=0.0`, Wave 9):** Kept self-DOW rate at `0.00–0.03` while unfreezing macro and combat policy heads.
- **Causal Per-Difficulty Complete-Episode Quotas (Bug #18, Wave 10B/11):** Prince Archipelago runs ~2× faster and ~2.3–2.6× longer per episode than King losses, flooding arrival-order batches with `72–83%` Prince rows and causing severe negative transfer on King defense (`T100_mil 41.1 → 29.4`). Complete-episode Turn-0 quotas restored `73–100%` King+Emperor training batches with `0` false terminal flags.
- **BPTT Mid-Turn `M_t` Parity (Bug #19) & Entropy Ratchet Fix (Bug #23, Waves 11–12):** Fixed stale `M_{t-1}` fed to ~80% of mid-turn re-encoded rows and stopped monotone entropy collapse — lifting fresh unseen King Space deliveries to `25` SS parts (`4.17%` fresh King wins on Wave 12A).
- **C++ `FCST` Save/Load Engine & Exact Truncated GAE Bootstrapping (Bugs #25, #38, Wave 13):** Unlocked faithful short-horizon scenario rollouts and counterfactual save branching with verified reload parity and exact `V(s_T)` bootstrapping on truncated episodes.
- **72-Seed Fresh King Calibration (Council Hypothesis #5, Wave 12):** Revealed that `w7pi05`'s `58.3%` cap loss on legacy 36-seed dev panel `950001..950036` was optimistic (true fresh 72-seed baseline was `~72%`), proving the need for larger unseen evaluation panels (`72–100+` seeds).

---

## 3. Confirmed Dead Ends & Anti-Patterns (Never Repeat)

1. **Pure Turn-0 PPO Hyperparameter Tweaks:** 6 consecutive waves (Waves 8–13A) plateaued at `0–4.17%` King wins, `~67%` capital loss, and `0.49–0.60` K/D. Waiting 330 turns for 1 sparse outcome bit is too sample-inefficient to learn unit-level combat tactics.
2. **Confounding Multiple Variables in One Arm:** Changing `siege_share` AND `2× lr` together (Wave 13C) prevents clean causal attribution. Always isolate **one variable per experimental arm**.
3. **Trusting Training-Batch Metrics or Unweighted Ratios:** Mean-of-ratios K/D created a `1.006` mirage when true pooled K/D was `0.547`; rising `val_ev` and `14/14` accepted updates hid `0%` King win lift and `79%` Prince flooding.
4. **Mid-Episode Batch Slicing:** Truncating an episode mid-batch injects false terminal flags (`done=True`) and corrupts GAE returns. Always slice on complete-episode boundaries.
5. **Comparing GPU-Only Supervised Time vs End-to-End PPO Time:** Always benchmark **end-to-end** cost and wall-clock (including search/label generation, save restore, transfer, GPU optimization, and evaluation).
6. **40T Siege Scenario-Bank PPO (Waves 13B/13C, Hypotheses #6/#7 Falsified):** Mixing `35%` or `50%` causal 40T siege scenarios into PPO (`14/14` accepted updates each, `0` rollbacks, `~$33` combined) moved fresh-72 King `cap_lost` by `-1.4pp` (`p=1.00`) and `+5.6pp` (`p=0.50`) vs `w7pi05`, with `1/72` wins each vs `2/72`. More siege *exposure* under the same PPO signal does not teach defense; do not rerun with different shares or learning rates.
7. **Launching Cloud Work Attached to the Director Process:** The 22:06Z Stage-1 search died with the director's 1800s timeout and left an empty output dir. Any job longer than a few minutes must run under `setsid nohup` with its own `finally:` teardown and a status file the next cycle can read.
8. **Imitating the Built-in AI's Whole Seat (Hypothesis #10, whole-seat half):** On 36 Turn-0 King seeds the built-in AI in our seat (Prince handicap vs King AIs) won `0/36` and lost its capital in `75.0%`, no better than `w7pi05` (`0/36`, `72.2%`), with fewer Apollo/SS. Whole-seat imitation of it has no measured upside. This does **not** cover its unit orders alone, which improved K/D (`0.586 -> 0.802`) and remain an open, cheap distillation candidate (§5, 23:20Z).

---

## 4. Governance: 3-Tier Promotion, Multi-Horizon Diagnostics & Budget Guardrails

### Three-Tier Promotion Ladder (Never Discard Useful Intermediate Gains OR Promote Noise)
- **Level 1 — Competency Promotion:** Verified lift on unseen isolated scenarios (combat, defense, mobilization, economy, Apollo/SS) with macro/economic retention verified.
- **Level 2 — Training Incumbent Promotion:** Meaningful **paired** improvement on identical full-game seeds across aggregate metrics (survival, K/D, science, Space funnel, economy) without material regression -> **becomes the new starting checkpoint** (stops resetting to `w7pi05` indefinitely!).
- **Level 3 — Official Champion Promotion:** Statistically convincing official win-rate victory on unseen/sealed maps (`900001..900036` strictly sealed for Deity certification).

### Multi-Horizon Capital-Loss Intervention Ladder (`-5T / -15T / -30T / -50T / -100T` Before Defeat)
- Do NOT assume capital losses are purely tactical: test counterfactual interventions at **5T** (emergency defense), **15T** (tactical positioning), **30T** (military preparation), **50T** (threat recognition), and **100T** (economic/military development) before historical defeats to identify which horizon gives the largest full-game lift per dollar.
- *Statistical nuance:* Failing to recover a save with 16 sampled rollouts only proves *that search procedure* failed to recover it, not that the state is mathematically unrecoverable.

### Expert Iteration Calibration, Short-Horizon Search & Remaining Budget Guardrails (`~$342` Remaining)
- **No arbitrary absolute teacher bars (e.g., `K/D >= 1.0`):** Expert Iteration is iterative — a teacher that improves on the incumbent (`0.525 -> 0.764`, `+45.5%` relative K/D) is valuable if the student captures even a fraction of that gain **search-free** on unseen saves and repeats. Judge teachers by reproducible incremental student transfer, not round-1 perfection.
- **Distinguish exogenous RNG from policy-action exploration:** Best-of-N selection bias inflates the *search* score, but does **not** prove the selected actions are unlearnable. Settle learnability empirically via a cheap (`~$2`) search-free distillation test before dismissing a search signal as coin-flip luck.
- **Required Expert Iteration controls:** Every distillation test MUST include: (1) **unmodified incumbent control**, (2) **equal data & optimizer steps** vs selection-free control, (3) **search-free pure neural eval**, (4) **FoW / future-RNG leakage check**, and (5) **economic/strategic retention check**.
- **Short-horizon counterfactual action search (top priority):** Move beyond whole-40T random trajectories to matched-RNG decision/1–3T counterfactual action branching from identical states (attack vs retreat vs reinforce vs focus-fire) for precise credit assignment.
- **4-Track Cheap Diagnostic Cap (`~$10` total before scaling):**
  1. `~$2` — Run cheap Phase-2 `best_of_16` distillation on existing Phase-1 data (`best_of_n` vs `ctrl_first_rollout` vs unmodified `w7pi05`, search-free on held-out saves).
  2. `~$3` — Short-horizon counterfactual action search (matched RNG, decision/1–3T branching).
  3. `~$3` — Multi-horizon pre-war causal intervention ladder (`-5T / -15T / -30T / -50T / -100T` before defeat; test causal intervention, not just AUC correlation).
  4. `~$2` — Tactical model capacity & observation representation test.
- **Budget discipline:** `~$10` 4-track diagnostics -> `~$25` controlled methodology tournament -> `~$50` full-game transfer & replication -> **hold `~$262` reserve strictly for the empirically proven winning methodology** (do NOT scale spend just because extra GCP quotas are approved).
- **Free-Lunch Speedup Targets:** Difficulty/scenario-aware worker allocation, C++ hot-loop & save-restore profiling, BF16/SDPA/`torch.compile` GPU benchmarks, and reusable counterfactual/expert datasets.

### Four Lean Always-On Specialist Analysts (`scripts/fc_specialist_analysts.py`)
Zero extra daemons and `$0` extra GCP: event-driven directly inside [`scripts/fc_director_supervisor.py`](../scripts/fc_director_supervisor.py) (`run_cycle()`, toggleable via `enable_specialists`) and runnable one-shot via CLI (`python3 scripts/fc_specialist_analysts.py --deterministic-only`). Each specialist runs a **Layer-1 deterministic Python pre-digester** (`$0`, `<5s`, pure local reads) followed by an optional **Layer-2 bounded event-gated read-only LLM synthesis** (rotating `claude`/`codex`/`agy`, falling back to `deterministic_only` on failure, deduplicated via `runs/specialist_reports/specialist_state.json` so idle cycles cost `$0`). Atomic JSON dossiers (`runs/specialist_reports/<specialist>_latest.json`) and a compact digest (`runs/specialist_reports/specialist_digest_latest.md`) feed both Councils and the Cloud Research Director:
1. **`deity_playbook_macro`** *(trigger: new eval artifact)* — Computes T50/T100/T150/T200 macro curves (`cities`, `pop`, `sci`, `workers`, `wonders`), solvency/happiness, `cap_lost_pct`, `apollo_to_ss_delivery_rate`, `embarked_loss_ratio`, and `win_modes` vs Quick-speed King→Deity targets, flagging the Top-3 binding non-combat gaps.
2. **`subsystem_obs_action_scout`** *(trigger: new `engine_sha256` or every 2 waves)* — Audits latest `batch.npz` + `metrics.json` across `SUB 0..14` for `HOLD`/`WAIT` paralysis (`SUB_CITY_PURCHASE >90%`, `SUB_DIPLOMACY_PROACTIVE >90%`), wonder pick share, `sub_grad_norm_by_sub`, `n_active_subsystems`, low-sample/starved heads (e.g., `SUB_RELIGION`), and `engine_sha256` drift.
3. **`search_teacher_curriculum`** *(trigger: new search/distillation/ladder artifact)* — Checks exogenous-RNG vs policy-action variance, train-vs-holdout balance, search-free `best_of_n` vs `ctrl_first_rollout` vs unmodified incumbent transfer, ladder peak horizon, and `$/K-D` ROI, emitting `GO / DISTILL_CHECK / SHIFT_HORIZON / REJECT_TEACHER` without arbitrary absolute K/D bars.
4. **`eval_control_budget_referee`** *(trigger: new wave/ledger/registry/budget state)* — Audits single-variable confounder discipline, pooled K/D vs ratio-mean integrity, paired McNemar/Wilson power, 3-tier `L1/L2/L3` promotion readiness, sealed-seed isolation, and `$10/$25/$50/$262` reserve compliance.

---

## 5. Chronological Research Log (Append New Entries Below)

- **2026-12-10 20:20 UTC — Book initialized:** Consolidated verified lessons from Waves 5–13A (`43` bugs logged/fixed in `runs/scientific_registry.db`, dual Spot A100 fleet live on Wave 13B/13C, `~$359` spendable remaining). Next entry due upon Wave 13B/13C evaluation and Stage-1 Tactical Capacity Diagnostic.
- **2026-12-10 22:30 UTC — Waves 13B/13C closed, Stage-1 Tactical EI relaunched detached (Hypothesis #8, Testing):**
  - **Empirically Verified (negative):** 13B (`35%` siege) and 13C (`50%` siege + `2x lr`) are both `NO-PROMOTE` on 72 fresh King seeds (table in §1). Only the fresh-72 panel was run; the legacy-36 King and 36 Emperor panels were skipped because neither arm cleared the screening bar. 9 consecutive flat waves.
  - **Bug found in the unlaunched diagnostic (Tested):** `fc_tactical_ei_diagnostic.py` defaulted `--lua-root` to `/home/guido/civ5-work/lua`, which does not exist (real path `.../data/lua`); fixed before relaunch.
  - **Design change (Implemented):** Best-of-16 selection is biased upward by chance alone, so the search worker now also writes a **selection-free control** dataset (first stochastic rollout per save, picked before outcomes are known). Phase 2 must train three arms from `w7pi05` with identical CE settings: `best_of_n`, `ctrl_first_rollout`, and `best_of_n + KL anchor`. Only `best_of_n` minus `ctrl` on the 22 held-out saves counts as Expert-Iteration signal.
  - **Readout to check first (`runs/stage1_tactical_ei_v1/phase1_search/phase1_summary.json`):** `per_save_survival_frac` splits the 50 train saves into always-lost / always-survived / mixed across 16 stochastic rollouts. If nearly all saves are all-or-nothing, the outcome is fixed by the save state and tactical search has no headroom at this horizon (move the bank earlier, before the siege is decided). If many are mixed, actions change the outcome and distillation is worth its GPU spend.
- **2026-12-10 22:35 UTC — Stage-1 search result: sampling around `w7pi05` contains no competent siege defense (Hypothesis #8 search stage Falsified; Empirically Verified on 872 rollouts, `cp_leak=0`):**
  - **Numbers (50 King siege train saves, 40T, binary `6d7a0e5c88b5`):** greedy `cap_lost 40.0%`, K/D `0.525`. 800 stochastic rollouts: `44.75%`, K/D `0.419` (sampling is *worse* than greedy; `T=0.55` worse than `T=0.35`). Best-of-16: `26.0%`, K/D `0.764`. The pre-registered bars were `>= 25pp` headroom and K/D `>= 1.0`; observed `14pp` and `0.764`.
  - **Most saves did not respond to sampled actions** (this shows 16-sample search from `w7pi05` could not change them, not that the states are unrecoverable)**:** 13 saves lost in 16/16 rollouts (median save turn `T127`, K/D `0.26`), 18 survived 16/16 (`T67.5`), 19 mixed (`T84`). Greedy never contradicted a determined save. On the 19 mixed saves stochastic survival is `50.7%`, so best-of-16 "rescues" all of them by construction; the whole `14pp` is what selecting on a coin flip would produce.
  - **Even cherry-picked trajectories lose more units than they kill.** Only `65/800` rollouts and `18/50` saves ever reach net K/D `>= 0`. Imitating best-of-16 therefore caps near K/D `0.76`; whole-trajectory self-sampling is not a usable expert.
  - **What this redirects:** the siege deficit looks set by the state the policy arrives in (army, timing), more than by unit moves inside the siege. Next test is Hypothesis #9 (Proposed): save-time state predicts the outcome (AUC `>= 0.80`), and earlier save points are more action-sensitive. Run it as the §4 multi-horizon ladder: the same 90-second headroom measurement on banks saved `-5T / -15T / -30T / -50T / -100T` before historical capital loss, to find the horizon where the `mixed` share and best-of-16 K/D peak. Phase 2/3 distillation was not run; if run, treat it as a capacity check only and require `best_of_n` to beat the selection-free control on held-out saves.
  - **Free-lunch note:** a 40T siege rollout takes `~17s` wall; the full 872-rollout search finished in `~90s` on 8 Spot VMs (about `$0.6` including one failed launch). Headroom measurements this cheap should precede every future scenario-bank PPO wave.
  - **Caveats:** held-out greedy `cap_lost` is `22.7%` (5/22) vs `40.0%` train, so the split is not difficulty-matched at this size; 40T survival is not a game win.
- **2026-12-10 23:20 UTC — Hypothesis #10 `PARTIAL`: built-in unit orders lift K/D but not capitals or wins, and the built-in AI playing the whole seat is no better than `w7pi05`; Hypothesis #9 step 1 falsified (Empirically Verified on 432 rollouts, `0` failed, `cp_leak=0`, binary `6d7a0e5c88b5`):**
  - **Design:** one seat, three controllers, paired on identical saves/seeds under the same Prince-seat-vs-King-AI handicap: `w7_greedy` (pure neural), `tact_sub` (`w7pi05` macro + built-in TacticalAI unit orders), `builtin_ai` (built-in AI plays the whole seat). Diagnostic arms only; nothing here changes the pure-neural policy.
  - **Full games, 36 Turn-0 King seeds `8600001..8600036` (12 per map):**
    | Arm | Wins | cap_lost | paired vs `w7` (rescued/regressed, McNemar) | Pooled K/D | Median cap-loss turn | Apollo / SS |
    | --- | --- | --- | --- | --- | --- | --- |
    | `w7_greedy` | `0/36` | `72.2%` | n/a | `0.586` | `T167` | `11 / 5` |
    | `tact_sub` | `0/36` | `61.1%` | `8/4`, `p=0.39` | `0.802` | `T189.5` | `7 / 0` |
    | `builtin_ai` | `0/36` | `75.0%` | `6/7`, `p=1.00` | `0.656` | `T203` | `5 / 0` |
  - **Siege saves, 72 x 40T:** `cap_lost` `34.7%` / `31.9%` (`p=0.79`) / `30.6%` (`p=0.55`); pooled K/D `0.552` / `0.741` / `0.975`. Per-save net K/D gain is real (`tact_sub` `+3.68 +/- 0.76`, `builtin_ai` `+7.31 +/- 1.11`) but does not convert to saved capitals. The capital outcome is identical under all three controllers on `55/72` saves and `18/36` full games (`16` lost by all, `2` kept by all).
  - **Reading:** the built-in unit orders are an incremental tactical teacher by the §4 standard (K/D `+37%` relative in full games, `+34%` on siege saves, same seat and handicap), but at this sample size the K/D gain does not show up as saved capitals or wins, and it comes with a weaker Space funnel (SS `5 -> 0`). The built-in AI playing the whole seat is no better than `w7pi05` on any outcome (wins `0/36`, 95% upper bound about `9.6%`). So `w7pi05` is already at built-in-AI level in this seat, and King wins need more than matching the engine's AI. No thresholds were pre-registered for H10 by the director who launched it; the verdict is `PARTIAL`, not a pass/fail against a bar.
  - **What it enables (Proposed):** `18,061` strict-matched built-in unit-order decisions on the 50 train saves are already packed (`runs/h10_teacher_diagnostic_v2/shard_XX_tact_teacher.npz`). They are a selection-free teacher, so they can join §4 track 1 as a fourth arm (`tact_teacher` vs `best_of_n` vs `ctrl_first_rollout` vs unmodified `w7pi05`, search-free on the 22 held-out saves, with the Space-funnel retention check).
  - **Hypothesis #9 step 1 (Falsified):** save turn predicts 40T capital loss with AUC `0.649` on the 72 saves (reproduced; `0.682` / `0.717` under the other two controllers), below the `0.65` bar. The previous director reported military might at `0.529` and a 10-feature leave-one-out model at `0.493`; I did not re-run those and no artifact was kept.
  - **Bug #46 (P2, infra; Fixed, Tested):** the first H10 run read parser keys that do not exist, so every game showed Apollo `0`, SS `0`, no capital-loss turn, and the ladder target list was empty. Fixed with a regression test and re-ran the 108 full games; win, capital and K/D outcomes reproduced exactly.
  - **Caveats:** 36 seeds cannot resolve an `11pp` capital-loss difference (the `tact_sub` result is compatible with a real moderate effect); these are not the official `960001..960072` seeds; `tact_sub` and `builtin_ai` are scored by the same event log but have no neural audit, so `cp_leak` is asserted for `w7_greedy` only.
- **2026-12-10 23:29 UTC — Multi-horizon ladder, PARTIAL read (Tested; 8/12 shards, 17 of 26 lost games, 711 rollouts, `0` failed; job still running at session end, final table owed from `runs/h10_ladder_v2`):**
  | Snapshot | Saves | `w7_greedy` reload control cap_lost | `w7_stoch` best-of-6 | Saves whose outcome varies across 6 samples | `tact_sub` (rescued/regressed) | `builtin_ai` (rescued/regressed) |
  | --- | --- | --- | --- | --- | --- | --- |
  | `-5T` | `17` | `94.1%` | `94.1%` | `5.9%` | `100.0%` (`0/1`) | `88.2%` (`1/0`) |
  | `-15T` | `17` | `88.2%` | `64.7%` | `29.4%` | `88.2%` (`2/2`) | `52.9%` (`8/2`) |
  | `-30T` | `17` | `76.5%` | `47.1%` | `47.1%` | `58.8%` (`6/3`) | `35.3%` (`7/0`) |
  | `-50T` | `17` | `70.6%` | `17.6%` | `70.6%` | `47.1%` (`4/0`) | `41.2%` (`6/1`) |
  | `-100T` | `11` | `63.6%` | `18.2%` | `81.8%` | `63.6%` (`1/1`) | `27.3%` (`5/1`) |
  - **First read (do not build on it until the 12-shard table is in):** five turns before the loss nothing helps; action sensitivity grows steadily the earlier the snapshot. A whole-seat built-in takeover rescues the most capitals at `-15T` to `-50T`, more than built-in unit orders alone, which points at pre-siege preparation decisions (production, positioning, diplomacy) over in-siege unit moves.
  - **Caveats:** capital loss is counted only inside a window ending `20T` after the original loss turn (`max(40, h+20)` turns), so a rescue may be a delay; best-of-6 is inflated by selection; the reload control itself drifts from the original game at longer horizons (`94% -> 64%` re-lost), so arms are comparable only to the same-snapshot control; the full-game result still stands that the built-in AI from Turn 0 does no better than `w7pi05`.

