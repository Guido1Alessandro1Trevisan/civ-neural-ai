# Civ 5 Neural AI — Master Experiment Book

> **One Source of Truth:** Every metric in the tables below is generated deterministically from [`results.jsonl`](results.jsonl) via [`render_book.py`](render_book.py). Never edit table numbers by hand — append or update `results.jsonl`, then run:
> ```bash
> python3 civ/experiments/render_book.py          # regenerate tables
> python3 civ/experiments/render_book.py --check  # CI drift check
> ```

---

## 1. Current Verified Records (Zero-Buff Prince Parity)

<!-- BEGIN:RECORDS_TABLE -->
| Benchmark | Best Verified Result | Holder | Architecture | Card |
| :--- | ---: | :--- | :--- | :--- |
| Fair vs. r3 (72g Prince Parity) | **94.4%** (`+492.2` Elo) | **M5 (v3_e7)** | v3-SimBa (1.07M) | [04_wave7_v3_e7_all6_champion](waves/04_wave7_v3_e7_all6_champion.md) |
| 50%-King (36g, 0-Buff Neural AI) | **63.9%** | **M4 (v3_e6)** | v3-SimBa (1.07M) | [03_wave6_v3_e6_coev](waves/03_wave6_v3_e6_coev.md) |
| 100%-King (36g, 0-Buff Neural AI) | **36.1%** | **M5 (v3_e7)** | v3-SimBa (1.07M) | [04_wave7_v3_e7_all6_champion](waves/04_wave7_v3_e7_all6_champion.md) |
| 50%-Emperor (36g, 0-Buff Neural AI) | **36.1%** | **M5 (v3_e7)**, **M6 (v3_e8)** | v3-SimBa (1.07M) | [04_wave7_v3_e7_all6_champion](waves/04_wave7_v3_e7_all6_champion.md), [05_wave8_v3_e8_h2h74_econ_autopsy](waves/05_wave8_v3_e8_h2h74_econ_autopsy.md) |
| 100%-Emperor (36g, 0-Buff Neural AI) | **8.3%** | **M4 (v3_e6)** | v3-SimBa (1.07M) | [03_wave6_v3_e6_coev](waves/03_wave6_v3_e6_coev.md) |
| H0 Settler Probe Keep Rate | **85.3%** | **Wave 5 Init (v3_init)** | v3-SimBa (1.07M) | [02_wave5_v3_simba_autopsy](waves/02_wave5_v3_simba_autopsy.md) |
<!-- END:RECORDS_TABLE -->

---

## 2. Master Milestone & Wave Leaderboard

<!-- BEGIN:LEADERBOARD_TABLE -->
| Run / Milestone | Arch | Brains | Fair WR | Fair Elo | 50% King | 100% King | 50% Emp | 100% Emp | Settler Keep | Mac ms/turn | Spot Cost | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| [M0 (burst1)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 3 | 77.8% | +217.6 | — | 0.0% | — | 0.0% | — | — | *(pre-cap)* | `MILESTONE` |
| [M1 (all5_b2)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 5 | 81.9% | +262.8 | 25.0% | 5.6% | — | 4.2% | — | — | $5.25 | `MILESTONE` |
| [M2 (all5_b6)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 5 | 72.2% | +166.0 | — | 11.1% | — | 4.2% | — | — | $4.00 | `MILESTONE` |
| [M3 (all5_b7)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 5 | 72.2% | +166.0 | 44.4% | 16.7% | — | 0.0% | — | — | $3.70 | `MILESTONE` |
| [Wave 1 (v2_e1)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 5 | 68.1% | +131.0 | 25.0% | 8.3% | 5.6% | 2.8% | — | — | $6.60 | `PARTIAL_KEEP` |
| [Wave 2 (v2_e2)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 5 | 63.9% | +99.0 | 25.0% | 2.8% | 8.3% | 0.0% | — | — | $6.90 | `REVERTED` |
| [Wave 3 (v2_e3)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 6 | 65.3% | +110.0 | 22.2% | 8.3% | 13.9% | 2.8% | — | — | $11.00 | `WARM_START` |
| [Wave 4 (v2_e4)](waves/01_m0_m3_v2_baselines.md) | v2 (179K) | 6 | 59.7% | +68.0 | 19.4% | 0.0% | 13.9% | 0.0% | — | — | $12.10 | `REVERTED` |
| [Wave 5 Init (v3_init)](waves/02_wave5_v3_simba_autopsy.md) | v3-SimBa (1.07M) | 6 | 70.8% | +154.1 | — | — | — | — | **85.3%** | — | $0.00 | `ANCHOR` |
| [Wave 5 (v3_e5 Live)](waves/02_wave5_v3_simba_autopsy.md) | v3-SimBa (1.07M) | 6 | 48.6% | -9.7 | 16.7% | 8.3% | 16.7% | 0.0% | 9.5% | — | $11.45 | `AUTOPSIED` |
| [M4 (v3_e6)](waves/03_wave6_v3_e6_coev.md) | v3-SimBa (1.07M) | 6 | 84.7% | +297.6 | **63.9%** | 19.4% | 25.0% | **8.3%** | 74.9% | — | $7.68 | `MILESTONE` |
| [M5 (v3_e7)](waves/04_wave7_v3_e7_all6_champion.md) | v3-SimBa (1.07M) | 6 | **94.4%** | **+492.2** | 55.6% | **36.1%** | **36.1%** | 5.6% | 44.4% | — | $10.00 | `MILESTONE` |
| [M6 (v3_e8)](waves/05_wave8_v3_e8_h2h74_econ_autopsy.md) | v3-SimBa (1.07M) | 6 | 91.7% | +416.6 | — | 25.0% | **36.1%** | 0.0% | — | — | $9.00 | `MILESTONE` |
| [M7 (v3_e9a)](waves/06_wave9a_v3_e9a_vts88_audit.md) | v3-SimBa (1.07M) | 6 | 80.6% | +246.9 | — | 13.9% | 16.7% | 2.8% | — | — | $14.60 | `MILESTONE` |
<!-- END:LEADERBOARD_TABLE -->

> **Spend Note:** Pre-cap `M0 (burst1)` preceded the `$300.00` campaign budget. Cumulative logged Spot spend across Bursts 1–9 + Campaign Waves 1–7 (including reverted diagnostic bursts) is **`$104.43`** (`$195.57` remaining; all `12` `civ5-beast-*` VMs deleted, all other GCP VMs `TERMINATED` at `$0/hr` verified).

---

## 3. Experiment Wave Cards

1. [**Card 01 — `v2` Baselines & Campaign Waves 1–4 (`M0`–`M3`, `v2_e1`–`v2_e4`)**](waves/01_m0_m3_v2_baselines.md)  
   3→5→6 brain scaling, `M0` (`77.8%` Fair / `1728.6` Grand League BT Elo), `M1` (`81.9%` Fair record), `M3` (`44.4%` 50%-King / `16.7%` 100%-King / `91.7%` Arch Fair), and the Wave 4 39× speedup control that exposed per-decision V-trace credit collapse.
2. [**Card 02 — Wave 5 (`v3_e5`): First `v3-SimBa` 1.07M Co-Ev & Settler-Collapse Autopsy**](waves/02_wave5_v3_simba_autopsy.md)  
   Offline distillation into `1.07M` `v3-SimBa` (`70.8%` Fair `v3_init`), new **`16.7%` 50%-Emperor record**, and the X-ray forensic proof of `H0` Settler collapse (`85.3% → 13.8% → 9.5%`) across four compounding root causes.
3. [**Card 03 — Wave 6 (`v3_e6` / Milestone `M4`): Fixed-Shaping `v3-SimBa` Co-Evolution**](waves/03_wave6_v3_e6_coev.md)  
   Fixed `r_shape` + `sub==1`, SPO + AlphaStar UPGO + elapsed-turn IMPALA V-trace, Dual-Magnet piKL, `DenseAuxHeadV3`, and SSE4.1/AVX2 `3.55×` C++ inference speedup; `29,084` games / `144` Major updates (`~$7.68` Spot) — **ALL-TIME RECORDS**: **`84.7%` Fair (`+297.6` Elo)**, **`63.9%` 50%-King**, **`19.4%` 100%-King**, **`25.0%` 50%-Emperor**, and first-ever **`8.3%` EMA / `5.6%` Live 100%-Emperor** wins, with Settler keep-rate restored (`74.9%` probe / `46.6%` live) and `0` actor forensics flags.
4. [**Card 04 — Wave 7 (`v3_e7` / Milestone `M5`): Full 6-Brain Unfrozen Champion, Exploiter & Hard-Rung Autopsy**](waves/04_wave7_v3_e7_all6_champion.md)  
   AlphaStar Main Exploiter (7A: `39` upd in `4m`, `51.4%` H2H vs `M4`), full 6-brain unfrozen co-ev with `vp_econ_bugfixes.diff` + `COEV1BIN` Zero-GIL pre-parser (7B: `107` Major, `23` CS, `106` Barb, `155` Tact, `186` Diplo, `159` EMA/`~165` Civics, `0` parse errors), and `1,440`-game `beta`/Soup sweep (7C) (`~$10.00` Spot) — **NEW ALL-TIME CHAMPION (`M5`)**: **`94.4%` Fair (`68–4`, `+492.2` Elo, `ACCEPT_H1`; `+6.9pp`/`+154` Elo pure RL gain over `M4` econ-parity)**, **`58.3%` H2H vs `M4`**, **`81.9%` H2H vs `M1`/`M3`**, **`36.1%` 100%-King** (`38.9%` soup; first-ever Pangaea `16.7%`), **`36.1%` 50%-Emperor** (`44.4%` soup), and **FIRST-EVER `19.4%` 50%-Immortal wins**, with `0` red flags across all 6 brains and a Pangaea hard-rung replay autopsy (`25.4%` `T<=100` Settler keep-rate, Wonder greed `1.2 vs 0.7`) proving Wave 8's exact cure.

See [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for the complete 6-brain `v3-SimBa` architecture, binary contract, SIMD kernels, and distributed IMPALA/SPO/piKL training loop.

---

## 4. Standardized Evaluation Protocol

Every candidate milestone is evaluated through the same sealed harness (`civ/v2/eval/eval_chains.py`, `weight_forensics.py`, `loss_autopsy.py`):

1. **Zero-Cheat Prince Parity (`HANDICAP_PRINCE`):**  
   Neural AI seats ALWAYS play with **zero resource, yield, combat, or starting-unit cheats** (`HANDICAP_PRINCE`). On Rung 2 handicap ladders (`50%-King`, `100%-King`, `50%-Emperor`, `100%-Emperor`), *only* the Vox Populi `r3_baseline` opponent receives scaled handicap bonuses (`CIV5_NN_OPPONENT_HANDICAP`).
2. **6-Civ FFA Across Three Map Archetypes (`200` Turns):**  
   Balanced `1:1:1` split across **Pangaea** (land macro/war), **Continents** (mixed land + cross-ocean invasion), and **Archipelago** (naval/amphibious projection) on `WORLDSIZE_SMALL`, `GAMESPEED_STANDARD`, `6` major civs.
3. **Paired-Seed EVEN/ODD Mirror Matches:**  
   Every map seed runs twice with swapped seat masks — **EVEN** (`0x55555555`: 3 NN seats vs. 3 opponents) and **ODD** (`0xAAAAAAAA`: exact seat swap on the identical map/spawn seed) — cancelling spawn and civ-roll variance.
   - Rung 1 Fair / H2H: `12` pairs × `3` maps × `2` mirrors = **`72` games**.
   - Rung 2 Handicap Ladder: `6` pairs × `3` maps × `2` mirrors = **`36` games** per rung.
   - Rung 3 Grand League: Round-robin mirror pairs with **Bradley-Terry MLE Elo** (`r3_baseline = 1500.0`) and `95%` bootstrap CIs.
4. **Paired-Seed Trinomial GSPRT:**  
   Sequential hypothesis test over EVEN/ODD pair outcomes `{0, 0.5, 1}` with `p0 = 0.50`, `p1 = 0.55`, `alpha = beta = 0.05` (`LLR = (N/2) * ln((s0^2 + 0.05) / (s1^2 + 0.05))`, bounds `±2.944`) to reject noise promotions.
5. **Weight Forensics (`weight_forensics.py`):**  
   Automated lobotomy & health audit across all 6 `.cvnn` brains flagging `FROZEN_MODULE` (`RelChg < 0.005`), `NORM_EXPLOSION` (`>2.0×` base or `MaxAbs > 3.0`), `DEAD_NEURONS` (`>10%`), `NaN/Inf`, `SATURATED_GATES` (`|b| > 3.5`), and `BETA_DRIFT` (`beta ∉ [0.1, 3.0]`), plus `civ_emb` rank, `plan_gru` open-rate, and `10D` FiLM sensitivity.
6. **X-Ray Loss Autopsy & Settler Probe (`loss_autopsy.py`):**  
   Decomposes every loss into five mutually-exclusive primary causes (`Early Rush Death <T90`, `Econ/Sci/Pop Snowball Deficit`, `Happiness Collapse`, `Tactical Attrition`, `Diplomacy Dogpile`), logs Turn `50/100/150/200` empire gap tables vs. the winning opponent, and measures offline `H0` Settler retention rate to catch early-expansion collapse before promotion.
