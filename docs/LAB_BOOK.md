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
| Stage-1 Tactical EI Diagnostic | *Running* | FoW-legal Best-of-16 search on 50 King siege saves -> CE distill vs selection-free control | 50 train + 22 held-out saves | Pending | Pending | Pending | Pending | `RUNNING` |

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

---

## 4. Governance: 3-Tier Promotion, Multi-Horizon Diagnostics & Budget Guardrails

### Three-Tier Promotion Ladder (Never Discard Useful Intermediate Gains OR Promote Noise)
- **Level 1 — Competency Promotion:** Verified lift on unseen isolated scenarios (combat, defense, mobilization, economy, Apollo/SS) with macro/economic retention verified.
- **Level 2 — Training Incumbent Promotion:** Meaningful **paired** improvement on identical full-game seeds across aggregate metrics (survival, K/D, science, Space funnel, economy) without material regression -> **becomes the new starting checkpoint** (stops resetting to `w7pi05` indefinitely!).
- **Level 3 — Official Champion Promotion:** Statistically convincing official win-rate victory on unseen/sealed maps (`900001..900036` strictly sealed for Deity certification).

### Multi-Horizon Capital-Loss Intervention Ladder (`-5T / -15T / -30T / -50T / -100T` Before Defeat)
- Do NOT assume capital losses are purely tactical: test counterfactual interventions at **5T** (emergency defense), **15T** (tactical positioning), **30T** (military preparation), **50T** (threat recognition), and **100T** (economic/military development) before historical defeats to identify which horizon gives the largest full-game lift per dollar.
- *Statistical nuance:* Failing to recover a save with 16 sampled rollouts only proves *that search procedure* failed to recover it, not that the state is mathematically unrecoverable.

### Expert Iteration Controls & Remaining Budget Guardrails (`~$342` Remaining)
- Every Expert Iteration / distillation test MUST include: (1) **unmodified incumbent control**, (2) **equal data & optimizer steps** vs selection-free control, (3) **search-free pure neural eval**, (4) **FoW / future-RNG leakage check**, and (5) **economic/strategic retention check**.
- **Budget discipline:** `~$5` capacity/recoverability diagnostics -> `~$25` controlled methodology tournament -> `~$50` full-game transfer & replication -> **hold `~$262` reserve strictly for the empirically proven winning methodology** (do NOT scale spend just because extra GCP quotas are approved).
- **Free-Lunch Speedup Targets:** Difficulty/scenario-aware worker allocation, C++ hot-loop & save-restore profiling, BF16/SDPA/`torch.compile` GPU benchmarks, and reusable counterfactual/expert datasets.

---

## 5. Chronological Research Log (Append New Entries Below)

- **2026-12-10 20:20 UTC — Book initialized:** Consolidated verified lessons from Waves 5–13A (`43` bugs logged/fixed in `runs/scientific_registry.db`, dual Spot A100 fleet live on Wave 13B/13C, `~$359` spendable remaining). Next entry due upon Wave 13B/13C evaluation and Stage-1 Tactical Capacity Diagnostic.
- **2026-12-10 22:30 UTC — Waves 13B/13C closed, Stage-1 Tactical EI relaunched detached (Hypothesis #8, Testing):**
  - **Empirically Verified (negative):** 13B (`35%` siege) and 13C (`50%` siege + `2x lr`) are both `NO-PROMOTE` on 72 fresh King seeds (table in §1). Only the fresh-72 panel was run; the legacy-36 King and 36 Emperor panels were skipped because neither arm cleared the screening bar. 9 consecutive flat waves.
  - **Bug found in the unlaunched diagnostic (Tested):** `fc_tactical_ei_diagnostic.py` defaulted `--lua-root` to `/home/guido/civ5-work/lua`, which does not exist (real path `.../data/lua`); fixed before relaunch.
  - **Design change (Implemented):** Best-of-16 selection is biased upward by chance alone, so the search worker now also writes a **selection-free control** dataset (first stochastic rollout per save, picked before outcomes are known). Phase 2 must train three arms from `w7pi05` with identical CE settings: `best_of_n`, `ctrl_first_rollout`, and `best_of_n + KL anchor`. Only `best_of_n` minus `ctrl` on the 22 held-out saves counts as Expert-Iteration signal.
  - **Readout to check first (`runs/stage1_tactical_ei_v1/phase1_search/phase1_summary.json`):** `per_save_survival_frac` splits the 50 train saves into always-lost / always-survived / mixed across 16 stochastic rollouts. If nearly all saves are all-or-nothing, the outcome is fixed by the save state and tactical search has no headroom at this horizon (move the bank earlier, before the siege is decided). If many are mixed, actions change the outcome and distillation is worth its GPU spend.
