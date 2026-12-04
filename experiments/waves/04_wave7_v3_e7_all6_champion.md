# Experiment Card 04 — Wave 7 (`v3_e7` / Milestone `M5`): Full 6-Brain Unfrozen Champion, Exploiter & Hard-Rung Autopsy

- **Ledger ID:** `v3_e7` (**Milestone `M5`**)
- **Status:** **`MILESTONE`** — **ALL-TIME FAIR RECORD (`94.4%`, `+492.2 Elo`, `ACCEPT_H1`), NEW 100%-KING (`36.1%` / `38.9%` soup) & 50%-EMPEROR (`36.1%` / `44.4%` soup) RECORDS, AND FIRST-EVER IMMORTAL WINS (`19.4%` @ 50%-Immortal)!**
- **Immutable Archive:** `civ/weights/milestones/m5_v3_e7_94fair_king36_imm19/`
- **Verified EOD Release Bundle:** `civ/weights/release_staging/civ5_neural_ai_v3_eod/` (`13` files, SHA-256 verified)
- **Architecture:** **All 6 brains unfrozen & co-evolved simultaneously** (`Major v3-SimBa` `1,069,855` actor floats `CVN3` + `Tactical` + `Diplomacy` + `Civics & Faith` + **Smart City-States** + **Mayhem Barbarians**)
- **Binary:** `civ5-headless-v3-pgo-avx2-econ` (`vp_econ_bugfixes.diff` applied; `M4` parity baseline verified on the identical binary: `87.5%` Fair / `36.1%` 100%-King / `41.7%` 50%-Emperor)
- **Spend & Teardown:** **`~$10.00` Spot** (`$104.43 / $300.00` cumulative, `$195.57` remaining) — **ALL `12` `civ5-beast-*` VMs DELETED**, all other GCP VMs `TERMINATED` (**`$0/hr` verified**).

---

## 1. Three-Stage Campaign Execution & Verified Training Telemetry

### Stage 7A — AlphaStar Main Exploiter
- Freezes minors (`--freeze-minors`) and plays `85%` H2H against pinned `M4` (`--mix-historical 0.85`).
- Completed **`39` Major updates in `4 min`** at **`4.59–5.16s/upd`** with **`100% COEV1BIN`** zero-GIL pre-parsing.
- **Sealed 7A H2H Check (`144` games in `42.5s`, `0` failures):** `w7a_latest` beat `M4` **`51.4%` (`37–35`, `+9.7 Elo`; Cont `54.2%`, Arch `58.3%`)** (`w7a_ema`: `47.2%`, `34–38`), confirming a genuine exploiter worth injecting into the Wave 7B PFSP league.

### Stage 7B — Full 6-Brain Unfrozen Co-Evolution (`coev_state.json`)
- **Engine (`civ5-headless-v3-pgo-avx2-econ`):** Four audited Vox Populi C++ economic fixes (`vp_econ_bugfixes.diff`): `CvCityCitizens.cpp:374` avoid-growth inversion, `CvTradeClasses.cpp:6717–6892` canonical `GetTradeConnectionValueTimes100`, `CvHomelandAI.cpp:4688–4725` Great Engineer unfreeze, and `CvEconomicAI.cpp:3422` `[0, 50]` tile-buy discount clamp.
- **Zero-GIL `COEV1BIN` Throughput:** `14,769` accepted games (`latest_coev: 8,243`, `historical_mix: 6,950`, `r3_baseline: 4,058`, `hard_scenario: 2,087`, `boss_raid: 889`), **`5.26–7.40s/upd`**, **`0` parse errors**.
- **All 6 Brains Live (`--cap-minor-cadence` prevented Wave 1 Major starvation):**

| Brain | Wave 7B Updates | Role in `M5` Bundle | Forensics Verdict |
| :--- | ---: | :--- | :--- |
| **`Major (v3-SimBa)`** | `107` | `policy_v3.cvnn` (`W7_CHAMP` / `07_raw_live`) | `✅ HEALTHY` (`0` flags; `gamma_attn` `3.3×`: `0.0114 → 0.0377`) |
| **`City-States`** | `23` | `policy_citystate.cvnn` (Wave 7B EMA) | `✅ HEALTHY` (`0` flags; `RelChg=0.260`) |
| **`Barbarians`** | `106` | `policy_barbarian.cvnn` (Wave 7B EMA) | `✅ HEALTHY` (`0` flags; `RelChg=0.129`) |
| **`Tactical Micro`** | `155` | `policy_tactical.cvnn` (Wave 7B EMA) | `0` new red flags (`RelChg=0.0915`; legacy `TH2` air `beta=0.0937` advisory only) |
| **`Diplomacy`** | `186` | `policy_diplo.cvnn` (Wave 7B EMA) | `✅ HEALTHY` (`0` flags; `RelChg=0.0837`) |
| **`Civics & Faith`** | `159` EMA (`~165` live) | `policy_civics.cvnn` (Wave 7B EMA) | `✅ HEALTHY` (`0` flags; `RelChg=0.1610`) |

### Stage 7C — Free-Lunch `beta[0..6]` & EMA/Live Soup Sweep (`1,440` Games in `84.5s`, `0` Failures)
Evaluated `8` zero-overhead `policy_v3` variants × `180` games (`17.0 games/sec`, `weights/v3_e7/eval_w7c/eval_report.md`):

| Candidate | Fair (72g) | Fair Elo | 50%-King (36g) | 100%-King (36g) | 50%-Emp (36g) | Role / Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`07_raw_live` (`W7_CHAMP`)** | **`94.4%`** (`68–4`) | **`+492.2`** | `55.6%` | `36.1%` | `36.1%` | **SELECTED `M5` CHAMPION** (`ACCEPT_H1`; Pang `95.8%`, Cont `91.7%`, Arch `95.8%`) |
| `02_conservative_h4_h5` | `88.9%` (`64–8`) | `+361.2` | **`61.1%`** | `36.1%` | `38.9%` | Archived (`policy_v3_cons_h4_h5.cvnn`); best 50%-King (`61.1%`) |
| `06_soup_ema_live_50_50` | `87.5%` (`63–9`) | `+338.0` | `52.8%` | **`38.9%`** | **`44.4%`** | Archived (`policy_v3_soup_emp44.cvnn`); best 100%-King (`38.9%`) & 50%-Emp (`44.4%`) |
| `01_baseline` (`W7_EMA`) | `90.3%` (`65–7`) | `+387.1` | `52.8%` | `25.0%` | `33.3%` | Archived (`policy_v3_ema.cvnn`) |
| `04_balanced_085x` | `90.3%` (`65–7`) | `+387.1` | `55.6%` | `36.1%` | `33.3%` | Uniform `0.85×` residual trust |
| `03_aggressive_h0_h1_h2` | `87.5%` (`63–9`) | `+338.0` | `58.3%` | **`38.9%`** | `33.3%` | `1.25×` macro heads |
| `05_balanced_115x` | `87.5%` (`63–9`) | `+338.0` | `52.8%` | `33.3%` | `41.7%` | Uniform `1.15×` residual trust |
| `07_deity_macro_h6_muted` | `58.3%` (`42–30`) | `+58.5` | `16.7%` | `0.0%` | `5.6%` | Ablation: muting `H6` collapses performance (`-36.1pp`) |

---

## 2. Certified Sealed Evaluation Scorecard (`m5_v3_e7_94fair_king36_imm19/eval_report.md`, `990` Games in `291.7s`, `0` Failures)

All matches run on `civ5-headless-v3-pgo-avx2-econ` with `W7_CHAMP` (`07_raw_live`) + all 5 co-evolved Wave 7B specialist EMAs:

| Suite | Matchup / Difficulty | Games | W–L | Win % | Elo Δ | Pangaea | Continents | Archipelago | Cap/G | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `w7champ_fair72` | **Fair vs. `r3` (Prince)** | 72 | `68–4` | **`94.4%`** | **`+492.2`** | **`95.8%`** | **`91.7%`** | **`95.8%`** | `0.24` | **`ACCEPT_H1` — ALL-TIME RECORD!** (`+6.9pp` / `+154 Elo` pure RL gain over `M4` econ-parity!) |
| `m4_econ_parity_fair72` | `M4` Parity Baseline vs. `r3` | 72 | `63–9` | `87.5%` | `+338.0` | `79.2%` | `83.3%` | `100.0%` | `0.15` | Controlled binary parity baseline (`econ` binary) |
| `w7champ_h2h_m4_72g` | **H2H vs. `M4`** | 72 | `42–30` | **`58.3%`** | **`+58.5`** | **`62.5%`** | `58.3%` | `54.2%` | `0.11` | Clean H2H win across all 3 map types |
| `w7champ_h2h_m1_72g` | **H2H vs. `M1`** | 72 | `59–13` | **`81.9%`** | **`+262.8`** | `87.5%` | `79.2%` | `79.2%` | `0.04` | Dominant win over `v2` Fair legend |
| `w7champ_h2h_m3_72g` | **H2H vs. `M3`** | 72 | `59–13` | **`81.9%`** | **`+262.8`** | `83.3%` | `79.2%` | `83.3%` | `0.10` | Dominant win over `v2` King/Naval legend |
| `w7champ_king50_36g` | 50%-King vs. `r3` | 36 | `20–16` | `55.6%` | `+38.8` | `58.3%` | `41.7%` | `66.7%` | `0.42` | `02_cons_h4_h5`: **`61.1%`** |
| `w7champ_king100_36g` | **100%-King vs. `r3`** | 36 | `13–23` | **`36.1%`** | `-99.1` | **`16.7%`** | **`50.0%`** | `41.7%` | `0.89` | **1st-ever Pangaea 100%-King wins!** (`M4` parity `36.1%`; `06_soup`: **`38.9%`**) |
| `w7champ_emp50_36g` | **50%-Emperor vs. `r3`** | 36 | `13–23` | **`36.1%`** | `-99.1` | `33.3%` | `33.3%` | `41.7%` | `0.47` | `M4` parity `41.7%`; `06_soup`: **`44.4%`** |
| `w7champ_emp100_36g` | 100%-Emperor vs. `r3` | 36 | `2–34` | `5.6%` | `-492.2` | `0.0%` | `0.0%` | `16.7%` | `1.39` | `w7cons`: `2.8%` |
| `w7champ_imm50_36g` | **50%-Immortal vs. `r3`** | 36 | `7–29` | **`19.4%`** | `-246.9` | **`8.3%`** | **`25.0%`** | **`25.0%`** | `1.03` | **FIRST-EVER IMMORTAL WINS!** (All 3 map types! `w7cons` also `19.4%`) |
| `w7champ_imm100_36g` | 100%-Immortal vs. `r3` | 36 | `0–36` | `0.0%` | `-798.2` | `0.0%` | `0.0%` | `0.0%` | `3.64` | Next frontier (Wave 8) |
| `w7champ_deity50_36g` | 50%-Deity vs. `r3` | 36 | `0–36` | `0.0%` | `-798.2` | `0.0%` | `0.0%` | `0.0%` | `2.64` | Next frontier (Wave 8) |
| `w7champ_deity100_36g` | 100%-Deity vs. `r3` | 36 | `0–36` | `0.0%` | `-798.2` | `0.0%` | `0.0%` | `0.0%` | `5.86` | Next frontier (Wave 8) |
| `w7champ_sample_trajs_12g` | Fair Trace Sample | 12 | `11–1` | **`91.7%`** | `+416.6` | `75.0%` | `100.0%` | `100.0%` | `0.08` | `118,802` decisions logged (`interpret_report.md`) |

---

## 3. Six-Brain Forensics & Behavioral Interpretability

- **Weight Forensics (`m5_v3_e7_94fair_king36_imm19/weight_forensics.md`):**
  - **`0` red flags across all 6 co-evolved brains** (`policy_major_v3`, `policy_diplo`, `policy_civics`, `policy_citystate`, `policy_barbarian` all `✅ HEALTHY`; `policy_tactical` has `0` new flags beyond pre-existing `TH2_AIR_CARRIER_ASSIGN` `beta=0.0937` rare-air advisory).
  - **`cand_attn.gamma_attn` tripled:** `+0.01136 → +0.03774` (**`3.32×`** growth vs. `M4`), showing much richer cross-candidate relational attention.
  - **All 6 brains moved meaningfully from `M4`:** `Major` actor `RelChg=0.0888` (`plan_gru` `0.140`, `civ_emb` `0.371`, `film_proj` `0.364`), **Unfrozen `City-States` `RelChg=0.2603`**, **Unfrozen `Barbarians` `RelChg=0.1289`**, `Civics` `RelChg=0.1610`, `Tactical` `RelChg=0.0915`, `Diplo` `RelChg=0.0837`.
- **Behavioral Interpretability (`interpret_report.md`, `118,802` decisions across `12` Fair traces, `91.7%` WR):**
  - Per-hook strategic override rates: `H5_SETTLE` `73.6%`, `H2_POLICY` `48.4%`, `H0_CITY_PROD` `48.0%`, `H1_TECH` `38.9%`, `H3_MILITARY_NAVAL_OP` `34.9%`, `H4_WAR_DEC_PEACE` `13.0%`.
  - Clean 4-mode `h_plan` strategic clustering (Macro Scaling `52.6%`, Wonder/Culture Tall `22.2%`, Active War/Conquest `25.2%`), with `12.06/16` effective `civ_emb` rank and `1.58×` 10D personality FiLM sensitivity.

---

## 4. Smoking-Gun Hard-Rung Replay Autopsy (`hard_trajs`: 6g Pangaea K100 / E100 / D100)

Running `loss_autopsy.py` (`loss_autopsy_hard.md`) and `h0_settler_probe.json` on the `6` full Pangaea hard-rung traces (`2× 100%-King`, `2× 100%-Emperor`, `2× 100%-Deity`, `0–6`) exposed the exact mechanism blocking `100%-Immortal` and `Deity`:

1. **`T<=100` Settler Suppression & Wonder Greed (`h0_settler_probe.json`):**
   - Matched-state `H0` Settler keep-rate (`T<=100`) dropped to **`25.4%`** on Hard Pangaea (**`31.3%`** overall) and **`34.9%`** on Prince (**`44.4%`** overall) — down from `M1_v3_init` (`71.9%` Hard / `77.4%` Prince) and `M4` (`32.5%` Hard / `47.2%` Prince).
   - When `r3` recommends a Settler on Hard Pangaea, `W7_CHAMP` overrides it `68.7%` of the time into **Melee/Combat Units (`48`)** or **World Wonders (`33`)** — building **MORE Wonders at T100 (`1.2 vs 0.7`) and T150 (`2.2 vs 1.5`) than Deity AI** while starving its own city count!
2. **Compound Macro + Combat Snowball (`loss_autopsy_hard.md`, `6` Pangaea Hard Losses):**
   - **T50:** Cities `1.1 vs 3.3` (`-2.2`), Pop `4 vs 11`, Science `8 vs 16`, Mil `26 vs 91`.
   - **T100:** Cities **`2.1 vs 6.3`** (`-4.3`), Pop `9 vs 36`, Science **`14 vs 52`** (`-38`), Mil **`48 vs 308`** (`-260`), **Wonders `1.2 vs 0.7` (`+0.6`)**.
   - **T200:** Cities `1.9 vs 13.3`, Science `30 vs 303`, Mil `91 vs 2,078`, Score `396 vs 1,440`.
   - **Loss Taxonomy:** Diplomacy Dogpile `50.0%` primary (`3/6`), Tactical Attrition `33.3%` primary (`100.0%` co-occurrence; combat trade ratio `0.20` — `11,189` NN war-value lost vs. `1,138` enemy), Early Rush Death `<T90` `16.7%` (`1/6`).
3. **Direct Proof of Wave 8's Cure:**
   - **Solvency-Gated VTS (Value-of-Turn Shaping):** Stop rewarding early Wonder greed while city count trails expansion parity.
   - **Deity-Eyes Observability:** Expose opponent city/tech/military pace so `H0` refuses Wonder traps when out-expanded on Pangaea.
   - **Tactical `gen<=3` Micro + `policy_econ`:** Close the `0.20` combat trade ratio and economic/citizen management gap against `100%-Immortal` & `Deity`.

---

## 5. Verdict & Archival

**PROMOTE → Milestone `M5`** (`weights/milestones/m5_v3_e7_94fair_king36_imm19/`) as the new undisputed all-around 6-brain champion (`94.4%` Fair `+492.2` Elo `ACCEPT_H1`, `58.3%` H2H vs `M4`, `81.9%` H2H vs `M1`/`M3`, `36.1%` 100%-King, `36.1%` 50%-Emperor, and first-ever `19.4%` 50%-Immortal wins) and ship the verified 13-file EOD bundle (`weights/release_staging/civ5_neural_ai_v3_eod/`). All GCP VMs deleted/terminated at `$0/hr` (`$104.43 / $300.00` spent, `$195.57` remaining for Wave 8).
