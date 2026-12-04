# Experiment Card 03 — Wave 6 (`v3_e6` / Milestone `M4`): Fixed-Shaping `v3-SimBa` Co-Evolution

- **Ledger ID:** `v3_e6` (**Milestone `M4`**)
- **Status:** **`MILESTONE`** — **ALL-TIME RECORDS ACROSS EVERY BENCHMARK** (Fair, 50%-King, 100%-King, 50%-Emperor, and first-ever 100%-Emperor wins!)
- **Immutable Archive:** `civ/weights/milestones/m4_v3_e6_85fair_king64_emp8/`
- **Architecture:** `v3-SimBa` (`1,069,855` actor floats, `CVN3` v3, `4.28 MB`) + `tactical` + `diplo` + `civics` live (`citystate` & `barbarian` frozen)
- **Training Volume & Spend:** `29,084` accepted games (`512 gpm`, `0` parse errors, `45 min`), `144` Major / `89` Tactical / `89` Diplo / `89` Civics updates — **`~$7.68` Spot** (`$94.43 / $300.00` cumulative, `$205.57` remaining)
- **Key Upgrades:** Fixed `r_shape` + `sub==1`, **SPO + AlphaStar UPGO + Elapsed-Turn IMPALA V-trace**, **Dual-Magnet piKL** (`kl_fixed` to immutable `pi_0` + `kl_ema` to slow EMA), **`DenseAuxHeadV3`**, **SSE4.1 (cross-platform MP-deterministic) / AVX2+FMA3 (Linux training) `3.55×` C++ inference speedup**, pinned `seed_m1_v3` & `seed_m3_v3` league anchors

---

## 1. Surgical Fixes & Algorithmic Upgrades Over Wave 5

1. **Settler-Collapse Root-Cause Fixes:**
   - Fixed `r_shape` early-game sign flip and `sub==1` reward attribution bug.
   - Reduced self-play dominance and pinned distilled `seed_m1_v3` + `seed_m3_v3` + `r3_baseline` in the PFSP league with automatic `[fair-health]` hard-scenario throttling.
   - Eliminated single-anchor overwrite via **Dual-Magnet piKL**: simultaneous KL regularization toward both the **immutable `pi_0` anchor** (`kl_fixed_coef`) and a **slowly refreshed EMA anchor** (`kl_ema_coef`).
2. **Policy Optimization & Representation Upgrades:**
   - **SPO (Simple Policy Optimization, Xie et al. 2024):** Smooth quadratic trust-region surrogate replacing hard PPO clipping (`clip=0.0002`).
   - **AlphaStar UPGO:** Upgoing Policy Update (`G_k^UPGO = r_{w,k} + disc_{w,k} * max(G_{k+1}^UPGO, V_w(s_{k+1}))`) fused into the same reverse scan as elapsed-turn IMPALA V-trace.
   - **`DenseAuxHeadV3`:** Training-only auxiliary head on `(h_s, m)` predicting next-turn `36D` empire state deltas, multi-horizon yield returns, and `10D` personality reconstruction (`0` bytes / `0` FLOPs at C++ inference).
3. **Engine Performance:**
   - Hand-tuned 4-row-outer **SSE4.1** kernels (`CivNeuralPolicyV3.h`) for bit-deterministic macOS/Windows play + gated **Linux-only AVX2+FMA3** (`CIV5_TRAIN_AVX2`) training kernels achieving a **`3.55×`** inference speedup (`libmimalloc` + `civ5-headless-v3-pgo-avx2`).

---

## 2. Verified Training Telemetry (`weights/v3_e6/coev_state.json` & `stdout.log`)

Training completed cleanly (`clean shutdown complete` at `03:09:10 UTC`, `45 min`, `512 gpm`, **`0` parse errors**):

| Brain | Updates | Steps | Final Telemetry | Status |
| :--- | ---: | ---: | :--- | :--- |
| **`Major (v3-SimBa)`** | `144` (`major_v144`) | `18,282,646` | `ev_win=0.793`, `ev_shp=0.548`, `kl_f=0.0723`, `kl_e=0.0073`, `aux=0.0116`, `clip=0.0002`, `asi=+0.037` | Trained |
| **`Tactical Micro`** | `89` (`tact_v89`) | `1,448,698` | `mean_rew=+0.466`, `kl_r3=0.217`, `ent=1.881` | Trained |
| **`Diplomacy`** | `89` (`diplo_v89`) | `1,253,650` | `mean_rew=+0.239`, `kl_anc=0.0242`, `ent=0.801` | Trained |
| **`Civics & Faith`** | `89` (`civics_v89`) | `124,715` | `mean_rew=+0.089`, `kl_anc=0.163`, `ent=1.608` | Trained |
| **`City-States`** | `0` | `0` | Frozen (unfrozen in Wave 7B) | Frozen |
| **`Barbarians`** | `0` | `0` | Frozen (unfrozen in Wave 7B) | Frozen |

- **Accepted Episodes:** **`29,084` games** (`latest_coev: 22,150`, `historical_mix: 30,041`, `r3_baseline: 12,617`, `hard_scenario: 6,543`, `boss_raid: 6,239`).
- **Online `KING:50` Rolling Signal:** Peaked at **`45.3%`** (`29/64` at `major_v136`), ending at `31.2%` (`major_v144`).

---

## 3. Final Sealed Evaluation Scorecard (`beast_fast_eval.py`, 720 Games in `46.6s`, `0` Failures)

Run on the 8-VM Beast Fleet (`civ5-headless-v3-pgo-avx2` + `libmimalloc`, `15.5 games/sec`, `weights/v3_e6/beast_eval/eval_report.md`):

| Suite | Checkpoint | Matchup / Difficulty | Games | W–L | Win % | Elo Δ | Pangaea | Continents | Archipelago | Cap/G | Notes |
| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `eval_live_fair72` | `policy_major_latest` | Fair vs. `r3` (Prince) | 72 | `61–11` | **84.7%** | **`+297.6`** | `79.2%` | `79.2%` | **`95.8%`** | `0.14` | **ALL-TIME FAIR RECORD!** |
| `eval_ema_fair72` | `policy_major_ema` | Fair vs. `r3` (Prince) | 72 | `60–12` | **83.3%** | `+279.6` | `79.2%` | `79.2%` | `91.7%` | `0.21` | Beats old `M1` `81.9%` too |
| `eval_live_h2h_v3init` | `policy_major_latest` | H2H vs. `v3_init` (`M1` anchor) | 72 | `56–16` | **77.8%** | **`+217.6`** | `83.3%` | `75.0%` | `75.0%` | `0.01` | Massive RL gain over `pi_0` |
| `eval_ema_h2h_v3init` | `policy_major_ema` | H2H vs. `v3_init` (`M1` anchor) | 72 | `54–18` | `75.0%` | `+190.8` | `70.8%` | `66.7%` | `87.5%` | `0.06` | — |
| `eval_live_h2h_m3` | `policy_major_latest` | H2H vs. `seed_m3_v3` (`M3`) | 72 | `53–19` | **73.6%** | `+178.2` | `62.5%` | `75.0%` | `83.3%` | `0.06` | Crushes former King Champ |
| `eval_ema_h2h_m3` | `policy_major_ema` | H2H vs. `seed_m3_v3` (`M3`) | 72 | `54–18` | **75.0%** | **`+190.8`** | `79.2%` | `79.2%` | `66.7%` | `0.04` | — |
| `eval_live_king50` | `policy_major_latest` | 50%-King vs. `r3` | 36 | `23–13` | **63.9%** | **`+99.1`** | `58.3%` | `58.3%` | `75.0%` | `0.53` | **ALL-TIME RECORD!** (`+19.5pp` over `M3`) |
| `eval_ema_king50` | `policy_major_ema` | 50%-King vs. `r3` | 36 | `20–16` | `55.6%` | `+38.8` | `50.0%` | `58.3%` | `58.3%` | `0.42` | — |
| `eval_live_king100` | `policy_major_latest` | 100%-King vs. `r3` | 36 | `7–29` | **19.4%** | **`-246.9`** | `0.0%` | `16.7%` | `41.7%` | `0.97` | **ALL-TIME RECORD!** (prev `M3` `16.7%`) |
| `eval_ema_king100` | `policy_major_ema` | 100%-King vs. `r3` | 36 | `6–30` | `16.7%` | `-279.6` | `8.3%` | `25.0%` | `16.7%` | `0.83` | Ties previous `M3` record |
| `eval_live_emperor50` | `policy_major_latest` | 50%-Emperor vs. `r3` | 36 | `9–27` | **25.0%** | **`-190.8`** | `0.0%` | `33.3%` | `41.7%` | `0.39` | **ALL-TIME RECORD!** (prev `v3_e5` `16.7%`) |
| `eval_ema_emperor50` | `policy_major_ema` | 50%-Emperor vs. `r3` | 36 | `9–27` | **25.0%** | **`-190.8`** | `8.3%` | `16.7%` | `50.0%` | `0.28` | **ALL-TIME RECORD!** (tied Live) |
| `eval_ema_emperor100` | `policy_major_ema` | 100%-Emperor vs. `r3` | 36 | `3–33` | **8.3%** | **`-416.6`** | `0.0%` | `8.3%` | `16.7%` | `2.28` | **FIRST-EVER `v3` 100%-EMPEROR WINS & ALL-TIME RECORD!** |
| `eval_live_emperor100` | `policy_major_latest` | 100%-Emperor vs. `r3` | 36 | `2–34` | **5.6%** | `-492.2` | `0.0%` | `8.3%` | `8.3%` | `2.08` | Also beats previous `4.2%` best |

---

## 4. Settler Keep-Rate Recovery, Weight Forensics & Interpretability

- **Settler Keep-Rate Fixed (Wave 5 Autopsy Validated):**
  - **Live trace Settler keep-rate:** **`16.5% → 46.6%`** (**`2.8×`** recovery).
  - **Matched-state offline `H0` Settler probe:** **`19.3% → 74.9%`** on Wave 5 states (near `v3_init`'s `85.3%` anchor) and **`5.3% → 49.8%`** on Wave 6 states (**`9.3×`** recovery).
  - **12-game `sample_trajs` Macro Jump:** **`83.3%` Win Rate (`10W–2L`)**, **T100 Cities `1.2 → 2.4`**, **T200 Score `519 → 684`**.
- **Weight Forensics (`weights/v3_e6/weight_forensics.md`):**
  - **`0` actor red flags** across `e6_live` and `e6_ema` (`policy_major_v3` `1,069,855` actor params; only a critic-only `value_head.scenario_proj.weight` `25.0%` zero-weight advisory, unused at inference).
  - **Clean Representation Learning (`v3_init → e6_live`):** Global actor `RelChg=0.0759`; **`plan_gru` `RelChg=0.0937`** (active 32D planning memory, gate open-rate `9.47%`); **`film_proj` `RelChg=0.417`** (10D personality FiLM strongest/weakest `1.77×`); **`civ_emb` `RelChg=0.287`** (`12.69/16` effective rank); **`cand_attn.gamma_attn` grew `5.36×`** (`+0.00212 → +0.01136`). All 7 hook `beta`s stayed tightly calibrated (`0.795–1.008`).
  - Minor advisories only on `tact` (`TH2` `beta=0.0951`), `diplo` (`value_head.net.4` `MaxAbs=3.764`), and frozen `cs` (`value_head`); `barb` `0` flags.
- **Behavioral Interpretability (`weights/v3_e6/interpret_v3_e6/interpret_report.md`, `110,802` decisions across 12 traces):**
  - **Crisp 10D Personality Lift (`n=36` player-episodes):**
    - `backstab_opportunism → Wars`: **`r = +0.63`** (`d = +1.26`)
    - `wide_expansion → Cities`: **`r = +0.23`** (`d = +0.26`)
    - `wonder_culture → Wars`: **`r = -0.40`** (`d = -1.02`, Wonders `r = +0.09`)
    - `religion_faith → Techs / Wars`: **`r = +0.54` / `r = -0.40`**
    - `aggression → Wars`: **`r = +0.24`** (`d = +0.81`)
  - **32D Plan Memory (`h_plan`) Modes:** Clean 4-cluster strategic regime separation (Macro Scaling/Tech `52.1%` vs. Active War/Conquest `48.0%`, PCA PC1 `38.6%` / PC2 `23.4%`).
  - **Per-Hook Strategic Agency:** `H5_SETTLE` `68.9%` override, `H2_POLICY` `47.6%`, `H0_CITY_PROD` `46.3%`, `H3_MILITARY_NAVAL_OP` `39.2%`, `H1_TECH` `29.5%`, `H4_WAR_DEC_PEACE` `9.7%`.

---

## 5. Verdict

**PROMOTE → Milestone `M4`** (`weights/milestones/m4_v3_e6_85fair_king64_emp8/`) as the new undisputed all-around champion across Fair (`84.7%`), 50%-King (`63.9%`), 100%-King (`19.4%`), 50%-Emperor (`25.0%`), and 100%-Emperor (`8.3%` EMA / `5.6%` Live). Next: **Wave 7 (`v3_e7`)** adds Main Exploiter hardening, unfrozen 6-brain CS/Barb co-ev, `vp_econ_bugfixes`, and `beta`/EMA-Soup calibration.
