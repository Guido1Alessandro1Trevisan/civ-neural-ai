# Experiment Card 02 — Wave 5 (`v3_e5`): First `v3-SimBa` 1.07M Co-Ev & Settler-Collapse Autopsy

- **Ledger IDs:** `v3_init`, `v3_e5`
- **Architecture:** `v3-SimBa` (`1,069,855` actor floats, `CVN3` v3, `4.28 MB`) + 5 specialist brains (`policy_civics` live; `citystate` & `barbarian` frozen)
- **Training Volume:** `18,000+` accepted games, `7.37M` Major steps (`major_v58`), `1.43M` Tactical (`tact_v87`), `1.21M` Diplo (`diplo_v87`), `135K` Civics (`civics_v88`), **`0` parse errors**
- **Hardware & Spend:** `2× A100-40GB` + `8×` CPU Beast Fleet (`10/10` VMs verified `TERMINATED`), `65m` train + `4.5m` `804`-game eval — **`$11.45` Spot** (`$86.75` cumulative)

---

## 1. Hypothesis & Setup

1. **Offline Distillation (`v3_init`):** Distill `v2` champions (`M1`/`M3`) via KL distillation (`v3/distill_v2_to_v3.py`) into the new `1.07M`-param **SimBa Pre-RMSNorm Residual** backbone (`3× SimBaBlock`, `D_H=224`, `D_FF=336`, `D_M=32`, `D_CIV=16`, State-Conditioned Cross-Candidate Attention).
2. **200-Turn Elapsed-Turn V-Trace:** Replace Wave 4's broken per-decision discount with true elapsed-turn discounting across all 200 turns + 2-Pass PGO headless engine.

---

## 2. Full 15-Suite Sealed Scorecard (`792` Eval Games + `12` Trace Games = `804` Games)

| Suite (`weights/v3_e5/`) | Checkpoint | Matchup / Difficulty | Games | W–L | Win % | Elo Δ | Cap/G | Notes |
| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `eval_v3init_fair72` | `policy_v3_init` | Fair vs. `r3` (Prince) | 72 | `51–21` | **70.8%** | `+154.1` | `0.17` | Arch `75.0%`, Cont `70.8%`, Pang `66.7%` |
| `eval_v40_fair72` | `major_v40` | Fair vs. `r3` (Prince) | 72 | `43–29` | `59.7%` | `+68.4` | `0.18` | Pre-anchor-overwrite checkpoint |
| `eval_ema_fair72` | `policy_major_ema` | Fair vs. `r3` (Prince) | 72 | `41–31` | `56.9%` | `+48.6` | `0.22` | Smoothed Polyak EMA (`tau=0.96`) |
| `eval_live_fair72` | `policy_major_latest` | Fair vs. `r3` (Prince) | 72 | `35–37` | `48.6%` | `-9.7` | `0.08` | Post-`upd=40` Settler collapse |
| `eval_v40_h2h_v3init` | `major_v40` | H2H vs. `v3_init` | 72 | `23–49` | `31.9%` | `-131.4` | `0.06` | Drift already present by `v40` |
| `eval_ema_h2h_v3init` | `policy_major_ema` | H2H vs. `v3_init` | 72 | `22–50` | `30.6%` | `-142.6` | `0.15` | Confirmed `v3_init` > drifted EMA |
| `eval_live_h2h_v3init` | `policy_major_latest` | H2H vs. `v3_init` | 72 | `23–49` | `31.9%` | `-131.4` | `0.11` | Confirmed `v3_init` > `major_v58` |
| `eval_ema_king50` | `policy_major_ema` | 50%-King vs. `r3` | 36 | `7–29` | `19.4%` | `-246.9` | `0.33` | — |
| `eval_live_king50` | `policy_major_latest` | 50%-King vs. `r3` | 36 | `6–30` | `16.7%` | `-279.6` | `0.19` | **Arch `50.0%` (`6–6`)**, Cont/Pang `0.0%` |
| `eval_ema_king100` | `policy_major_ema` | 100%-King vs. `r3` | 36 | `1–35` | `2.8%` | `-617.6` | `0.78` | — |
| `eval_live_king100` | `policy_major_latest` | 100%-King vs. `r3` | 36 | `3–33` | `8.3%` | `-416.6` | `0.75` | — |
| `eval_ema_emperor50` | `policy_major_ema` | 50%-Emperor vs. `r3` | 36 | `2–34` | `5.6%` | `-492.2` | `0.42` | — |
| `eval_live_emperor50` | `policy_major_latest` | 50%-Emperor vs. `r3` | 36 | `6–30` | **16.7%** | `-279.6` | `0.53` | **New 50%-Emperor Record!** (Arch `33.3%`, Cont `8.3%`, Pang `8.3%`) |
| `eval_ema_emperor100` | `policy_major_ema` | 100%-Emperor vs. `r3` | 36 | `0–36` | `0.0%` | `-798.2` | `1.36` | — |
| `eval_live_emperor100` | `policy_major_latest` | 100%-Emperor vs. `r3` | 36 | `0–36` | `0.0%` | `-798.2` | `1.72` | — |

---

## 3. Weight Forensics & X-Ray Loss Autopsy

- **Weight Forensics (`weight_forensics.py`):** **`0` red flags (`HEALTHY`)** across all `v3-SimBa` Major checkpoints (`policy_v3_init`, `major_v40`, `policy_major_ema` `RelChg=0.0778`, `policy_major_latest`), `policy_civics`, and frozen `policy_barbarian`. Minor advisories only on `tactical` (`1` warn: `BETA_DRIFT`), `diplo` (`2` warns: `BETA_DRIFT`, `NORM_EXPLOSION`), and frozen `citystate` (`2` warns: `NORM_EXPLOSION`).
- **Smoking Gun (Offline `H0` Settler Probe):** Settler-build probability collapsed monotonically across RL updates:
  **`v3_init 85.3%` → `major_v40 13.8%` → `major_v58 9.5%`**.
- **In-Game Macro Gap (`loss_autopsy.py`, 12 traced games):**
  - `0.00` early rush deaths (`<T90`), yet `v58` averaged **`1.2` vs. `4.7` cities at Turn 100** (`-3.4` cities, `-9` pop, `-12` science) and **`2.8` vs. `7.7` cities at Turn 200** in losses (and `1.7` vs. `4.2` at T100 even in wins!).
  - **Econ / Science / Pop Snowball Deficit** co-occurred in **`100.0%`** of losses.

### Four Compounding Root Causes Proven & Fixed for Wave 6

1. **`r_shape` Turn 0–138 Sign Flip:** Negative potential-based shaping during early expansion actively punished building Settlers and founding early cities.
2. **`sub==1` Reward Attribution Bug:** Mis-aligned sub-turn reward attribution corrupted early-game credit assignment.
3. **Over-Concentrated `60%` Self-Play Ratio:** Both sides mutually drifted into passive 1–2 city Wonder/turtle equilibria without getting punished by fast-expanding opponents.
4. **`upd=40` Anchor Overwrite:** Overwriting the immutable `pi_0` anchor at update 40 locked in the already-drifted `v40` policy (`13.8%` Settler rate) and accelerated the final collapse to `9.5%`.

---

## 4. Verdict

**HOLD `policy_v3_init` as immutable `pi_0` anchor** and launch **Wave 6 (`v3_e6`)** with all 4 root causes fixed, Dual-Magnet piKL (separate fixed `pi_0` + moving EMA magnets), SPO + UPGO + `DenseAuxHeadV3`, and SSE4.1/AVX2 inference acceleration.
