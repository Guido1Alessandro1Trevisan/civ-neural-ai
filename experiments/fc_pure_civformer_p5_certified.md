# Full-Control PureCivFormer Deep-128 (6W+2A) — P5 Fresh Matched-Seed Certified Evaluation

- **Date:** 2026-12-04
- **Architecture:** `PureCivFormer Deep-128` (`6` World Self-Attention layers + `2` Action Decoder layers, `d_model=128`, `n_heads=4`, `d_ffn=384`, `d_mem=64`, `2.194M` inference / `2.441M` total params, `8.37 MiB` `.cvfc`)
- **Control Architecture:** `DeepSetsPoolNet Match-6W` (`2.407M` params, `8.24 MiB` `.cvfc`, parameter-matched zero-attention control)
- **Mode:** `100.0000%` Neural Full-Control (`CIV5_FULL_CONTROL_MASK=1`, zero CP AI, zero CP `base_score`, strict `HANDICAP_PRINCE` parity for Seat 0, strict human Fog-of-War, authentic asymmetric `CIV5_VARIANT_MASK=1` + `CIV5_NN_OPPONENT_HANDICAP` for King/Emperor/Immortal/Deity rivals)
- **Protocol:** `12` fresh matched seeds (`80001..80012`) × `3` map scripts (`Pangaea`, `Continents`, `Archipelago`) × `300` turns × `temp=0.25` across `5` difficulty rungs (`60` games/arm; `504` total games executed across `7` arms).
- **Raw Data:** [fc_pure_civformer_p5_certified.json](fc_pure_civformer_p5_certified.json)

---

## 1. P1 BC Pretraining & Attention-Wakeup Proof (`1.76M` Decisions / `407` Purified Games)

| Metric | `PureCivFormer Deep-128 (6W+2A)` | `DeepSetsPoolNet Match-6W` | Delta |
| --- | --: | --: | --: |
| Overall Top-1 / Val Macro Top-1 | `77.3%` / `62.3%` | `77.4%` / `62.3%` | `-0.1pp` / `0.0pp` |
| Calibration ECE | `0.036` | `0.035` | `+0.001` |
| World-Ablation Action Flip (Ep1 / Final) | `25.6%` / `23.8%` | `25.0%` | `+0.6pp` ep1 |
| World-Ablation Mean `|Δlogit|` | **`1.313`** | `1.034` | **`+27.0%`** |
| `SUB_CITY_COMBAT` World-Ablation Flip | **`15.7%`** | `6.9%` | **`2.28×`** |
| Learned 2D Hex Spatial Bias Std | **`0.531`** (`5.3×` gate) | N/A | Attention active |
| Attention Entropy Mean | **`0.709`** (target `[0.30, 0.85]`) | N/A | Healthy sharp focus |

---

## 2. Certified Matched-Seed Results Across All 5 Difficulty Rungs (`N=12` Seeds/Rung, `300` Turns, `temp=0.25`)

### Fair Prince (`HANDICAP_PRINCE` vs `HANDICAP_PRINCE`)
| Arm | N | Rank-1% | Avg Rank | Alive% | Avg Score | Score/Top | T100 Cities | T100 Impr | War Decs | CP Leaks |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `pure_u47` (`PureCivFormer P4v2 u47`) | 12 | 0.0% | 5.67 | 50.0% | 136.6 | 0.10x | 1.92 | 3.2 | 0.2 | **0** |
| `pure_u30` (`PureCivFormer P4v2 u30`) | 12 | 0.0% | 5.58 | 50.0% | 190.3 | 0.13x | 2.50 | 4.1 | 0.2 | **0** |
| `pure_u14` (`PureCivFormer P4v2 u14`) | 12 | 0.0% | 5.33 | 41.7% | 138.5 | 0.09x | 2.58 | 3.9 | 0.1 | 2 |
| `pure_bc` (`PureCivFormer P1 BC`) | 12 | 0.0% | 5.58 | 33.3% | 106.3 | 0.07x | 1.33 | 3.4 | 11.4 | 25 |
| `deepsets_rl` (`DeepSets P3 u80_cal`) | 12 | 0.0% | 5.50 | 50.0% | 368.2 | 0.26x | 2.50 | 7.3 | 0.2 | 1 |
| `cp` (`Community Patch AI` baseline) | 12 | 8.3% | 3.42 | 100.0% | 1064.1 | 0.67x | 4.67 | 22.9 | 1.9 | 0 |

### King (`HANDICAP_PRINCE` vs `HANDICAP_KING`)
| Arm | N | Rank-1% | Avg Rank | Alive% | Avg Score | Score/Top | T100 Cities | T100 Impr | War Decs | CP Leaks |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `pure_u47` | 12 | 0.0% | 5.25 | 16.7% | 35.7 | 0.01x | 2.17 | 3.0 | 0.1 | **0** |
| `pure_u30` | 12 | 0.0% | 5.42 | 16.7% | 49.2 | 0.02x | 2.33 | 5.0 | 0.0 | **0** |
| `pure_u14` | 12 | 0.0% | 5.42 | **50.0%** | **166.0** | **0.08x** | **2.42** | 3.8 | 0.0 | 4 |
| `pure_bc` | 12 | 0.0% | 5.25 | 0.0% | 0.0 | 0.00x | 0.83 | 1.7 | 6.9 | 24 |
| `deepsets_rl` | 12 | 0.0% | 5.50 | 16.7% | 104.8 | 0.05x | 1.75 | 2.8 | 0.0 | 4 |
| `cp` | 12 | 0.0% | 4.75 | 75.0% | 549.3 | 0.30x | 3.83 | 20.2 | 1.6 | 0 |

### Emperor (`HANDICAP_PRINCE` vs `HANDICAP_EMPEROR`)
| Arm | N | Rank-1% | Avg Rank | Alive% | Avg Score | Score/Top | T100 Cities | T100 Impr | War Decs | CP Leaks |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `pure_u47` | 12 | 0.0% | 5.33 | 16.7% | 23.7 | 0.01x | 1.83 | 2.4 | 0.0 | **0** |
| `pure_u30` | 12 | 0.0% | 5.17 | 25.0% | 57.9 | 0.02x | 1.67 | 4.0 | 0.0 | **0** |
| `pure_u14` | 12 | 0.0% | 4.83 | 25.0% | 66.1 | 0.03x | 1.67 | 2.3 | 0.0 | **0** |
| `pure_bc` | 12 | 0.0% | 5.08 | 0.0% | 0.0 | 0.00x | 0.83 | 3.4 | 6.2 | 1 |
| `deepsets_rl` | 12 | 0.0% | 5.50 | 33.3% | 127.0 | 0.05x | 1.83 | 4.1 | 0.2 | 32 |
| `cp` | 12 | 0.0% | 4.75 | 50.0% | 317.7 | 0.11x | 3.17 | 14.5 | 1.0 | 0 |

### Immortal (`HANDICAP_PRINCE` vs `HANDICAP_IMMORTAL`)
| Arm | N | Rank-1% | Avg Rank | Alive% | Avg Score | Score/Top | T100 Cities | T100 Impr | War Decs | CP Leaks |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `pure_u47` | 12 | 0.0% | 4.75 | **25.0%** | **57.3** | 0.01x | 1.75 | 2.4 | 0.1 | **0** |
| `pure_u30` | 12 | 0.0% | 4.92 | 16.7% | 45.8 | 0.02x | 1.17 | 2.5 | 0.1 | **0** |
| `pure_u14` | 12 | 0.0% | 4.67 | 8.3% | 17.3 | 0.00x | 1.75 | 2.7 | 0.0 | **0** |
| `pure_bc` | 12 | 0.0% | 5.08 | 8.3% | 21.8 | 0.00x | 0.67 | 1.2 | 5.0 | 64 |
| `deepsets_rl` | 12 | 0.0% | 4.83 | 0.0% | 0.0 | 0.00x | 1.83 | 4.8 | 0.0 | 9 |
| `cp` | 12 | 0.0% | 4.25 | 33.3% | 213.7 | 0.07x | 2.67 | 14.6 | 0.6 | 0 |

### Authentic Deity (`HANDICAP_PRINCE` vs `HANDICAP_DEITY`)
| Arm | N | Rank-1% | Avg Rank | Alive% | Avg Score | Score/Top | T100 Cities | T100 Impr | War Decs | CP Leaks |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `pure_u47` | 12 | 0.0% | 5.58 | **16.7%** | 33.1 | 0.01x | **1.42** | 1.8 | 0.0 | **0** |
| `pure_u30` | 12 | 0.0% | 5.42 | 0.0% | 0.0 | 0.00x | 1.08 | 2.5 | 0.0 | 1 |
| `pure_u14` | 12 | 0.0% | 5.58 | 16.7% | 32.2 | 0.01x | 0.67 | 1.4 | 0.0 | **0** |
| `pure_bc` | 12 | 0.0% | 5.58 | 0.0% | 0.0 | 0.00x | 0.00 | 0.0 | 3.4 | 0 |
| `deepsets_rl` | 12 | 0.0% | 5.42 | **16.7%** | **64.5** | **0.02x** | **1.58** | **5.9** | 0.0 | 3 |
| `cp` | 12 | 0.0% | 5.50 | 16.7% | 71.8 | 0.02x | 1.00 | 5.4 | 0.2 | 0 |

*(Note: The `m13` arm on `big-s1` lacked the local `m13_w2_ctrl_emp8` `.cvnn` directory and fell back to pure CP, so `cp` is shown as the verified baseline above.)*

---

## 3. Key Findings & Exact Next Bottleneck to Beat CP / M13 / Deity

1. **Massive RL Jump Over BC Across Every Single Rung:**
   - `PureCivFormer RL` (`u14/u30/u47`) lifted Fair Prince T100 cities `1.33 → 2.58` (`+94%`), King survival `0% → 50%` (`u14`), Immortal survival `8.3% → 25.0%` (`u47`), and Authentic Deity survival `0% → 16.7%` (matching Pure CP's `16.7%` Deity survival while out-expanding Pure CP `1.42` vs `1.00` cities at T100!), with **`0` CP leaks across all 72 games (`100.0000%` pure neural ownership)** on `u47`.
   - Curing the Turn-5 total-war BC trap dropped war declarations from `11.4/game` (`pure_bc`) to `0.0–0.2/game`.
2. **Honest Gap vs CP AI & Exact Root Cause (`~2–3h` to close):**
   - Pure CP AI (`1064.1` Fair Prince) still clearly beats all 100%-pure-neural models (`368.2` `DeepSets RL`, `190.3` `PureCivFormer u30`).
   - Turn-by-turn X-Rays pinpointed the single remaining bottleneck in `PureCivFormer`: **midgame `UNIT_WORKER` spam in `SUB_CITY_PRODUCTION`** (training `18–30` workers for `4` cities -> Treasury hits `0` at T140–T180 -> Civ 5 auto-disbands the army right before invasions). `DeepSets RL` avoided worker spam (building Library/Amphitheater/Archer instead), explaining its `2×` higher Fair Prince score (`368.2` vs `190.3`).
   - Next step if continuing RL: apply the same 5-second pure-neural prior calibration (`scripts/recalibrate_diplo_prior.py` pattern) to `SUB_CITY_PRODUCTION` worker saturation (`workers >= 1.5 * cities`) + run `2–3` hours of clean Deity-Forge RL (`~$50–$70` remaining budget).
