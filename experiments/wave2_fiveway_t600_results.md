# Wave 2 5-Way Matched Certified Evaluation Report

- **Arms (5):** `M12_base` (M12) vs `W2_Arm1_Ctrl` (A1) vs `W2_Arm2_Wstrat` (A2) vs `W2_Arm3_Deity` (A3) vs `W2_Arm4_CRN` (A4)
- **Binary:** `/home/guido/civ5-work/bin/civ5-headless-v4-pgo-avx2`
- **Generated:** 2026-12-04T22:29:01Z
- **Accounting:** **PASS (100% scheduled == counted)** — `840/840` games across `38` shards (0 missing)
- **Terminal Breakdown:** `engine_victory=648` | `time_victory=175` | `external_cutoff=17` | `missing=0`
- **Metrics:** `TrueVic%` (engine victory), `ScoreVic%` (TrueVic + TimeVic), `VTS%` (Wave 9A solvency-gated), `Cond TrueVic%`, `Score%` (final-turn score leader), `Med VicTurn`, `Med CapFall`.
- **Stats:** 5000 map-seed clustered bootstrap reps (alpha=0.05), exact two-sided McNemar test on matched `(map, seed, seat)` pairs. **Strictly separated cohorts — Ancient and Renaissance are NEVER pooled.**

## 1. 100% Outcome Accounting, Median VicTurn / CapFall & Victory Breakdown (Per Cohort x Arm)

| Cohort | Era | Turns | Arm | Sched | Counted | EngVic | TimeVic | ExtCut | Missing | Med EndTurn | Med VicTurn | Med CapFall (k/n) | Victory Breakdown | Check |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- | :---: |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `M12_base` | 36 | 36 | 11 | 25 | 0 | 0 | 500.0 | 477.0 (NN:478.0) | 362.0 (1/36) | Diplomatic:6, Space Race:5, Time:25 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W2_Arm1_Ctrl` | 36 | 36 | 16 | 20 | 0 | 0 | 500.0 | 486.0 (NN:487.0) | n/a (0/36) | Diplomatic:6, Space Race:10, Time:20 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W2_Arm2_Wstrat` | 36 | 36 | 12 | 24 | 0 | 0 | 500.0 | 488.0 (NN:486.0) | 363.0 (1/36) | Diplomatic:6, Space Race:6, Time:24 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W2_Arm3_Deity` | 36 | 36 | 7 | 29 | 0 | 0 | 500.0 | 486.0 (NN:488.0) | n/a (0/36) | Diplomatic:4, Space Race:3, Time:29 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W2_Arm4_CRN` | 36 | 36 | 10 | 26 | 0 | 0 | 500.0 | 481.5 (NN:481.5) | n/a (0/36) | Diplomatic:4, Space Race:6, Time:26 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `M12_base` | 36 | 36 | 29 | 7 | 0 | 0 | 471.5 | 464.0 | 333.0 (22/36) | Diplomatic:16, Space Race:13, Time:7 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm1_Ctrl` | 36 | 36 | 30 | 6 | 0 | 0 | 473.0 | 467.5 (NN:467.0) | 325.0 (20/36) | Diplomatic:14, Space Race:16, Time:6 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm2_Wstrat` | 36 | 36 | 26 | 10 | 0 | 0 | 481.5 | 461.0 (NN:458.5) | 321.0 (19/36) | Diplomatic:12, Space Race:14, Time:10 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm3_Deity` | 36 | 36 | 27 | 9 | 0 | 0 | 480.5 | 469.0 (NN:486.0) | 316.0 (20/36) | Cultural:1, Diplomatic:14, Space Race:12, Time:9 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm4_CRN` | 36 | 36 | 27 | 9 | 0 | 0 | 480.5 | 474.0 (NN:491.0) | 311.0 (23/36) | Cultural:1, Diplomatic:13, Domination:1, Space Race:12, Time:9 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `M12_base` | 36 | 36 | 33 | 3 | 0 | 0 | 438.5 | 435.0 | 203.0 (23/36) | Diplomatic:16, Domination:2, Space Race:15, Time:3 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm1_Ctrl` | 36 | 36 | 35 | 1 | 0 | 0 | 450.5 | 450.0 (NN:470.0) | 252.0 (24/36) | Cultural:1, Diplomatic:8, Domination:3, Space Race:23, Time:1 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm2_Wstrat` | 36 | 36 | 32 | 4 | 0 | 0 | 452.0 | 448.5 | 219.0 (27/36) | Cultural:1, Diplomatic:13, Domination:4, Space Race:14, Time:4 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm3_Deity` | 36 | 36 | 35 | 1 | 0 | 0 | 433.5 | 432.0 | 290.0 (29/36) | Cultural:1, Diplomatic:10, Domination:3, Space Race:21, Time:1 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W2_Arm4_CRN` | 36 | 36 | 35 | 1 | 0 | 0 | 435.5 | 435.0 | 188.0 (27/36) | Cultural:1, Diplomatic:11, Domination:3, Space Race:20, Time:1 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `M12_base` | 36 | 36 | 32 | 0 | 4 | 0 | 265.0 | 261.0 (NN:252.5) | 186.0 (16/36) | Diplomatic:7, ExternalCutoff:4, Space Race:25 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W2_Arm1_Ctrl` | 36 | 36 | 32 | 0 | 4 | 0 | 268.0 | 264.0 (NN:241.0) | 179.0 (13/36) | Diplomatic:9, ExternalCutoff:4, Space Race:23 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W2_Arm2_Wstrat` | 36 | 36 | 31 | 0 | 5 | 0 | 253.0 | 250.0 (NN:243.0) | 193.0 (13/36) | Diplomatic:12, ExternalCutoff:5, Space Race:19 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W2_Arm3_Deity` | 36 | 36 | 33 | 0 | 3 | 0 | 260.0 | 259.0 (NN:255.0) | 165.0 (15/36) | Diplomatic:5, ExternalCutoff:3, Space Race:28 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W2_Arm4_CRN` | 36 | 36 | 35 | 0 | 1 | 0 | 261.0 | 260.0 (NN:248.0) | 181.0 (10/36) | Diplomatic:8, ExternalCutoff:1, Space Race:27 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `M12_base` | 24 | 24 | 24 | 0 | 0 | 0 | 333.5 | 333.5 | 150.0 (24/24) | Diplomatic:2, Domination:2, Space Race:20 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W2_Arm1_Ctrl` | 24 | 24 | 24 | 0 | 0 | 0 | 338.0 | 338.0 | 116.5 (22/24) | Diplomatic:3, Domination:1, Space Race:20 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W2_Arm2_Wstrat` | 24 | 24 | 24 | 0 | 0 | 0 | 335.0 | 335.0 | 146.0 (23/24) | Cultural:2, Diplomatic:3, Domination:2, Space Race:17 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W2_Arm3_Deity` | 24 | 24 | 24 | 0 | 0 | 0 | 337.0 | 337.0 | 142.0 (23/24) | Diplomatic:1, Domination:2, Space Race:21 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W2_Arm4_CRN` | 24 | 24 | 24 | 0 | 0 | 0 | 334.0 | 334.0 | 113.5 (24/24) | Diplomatic:3, Domination:3, Space Race:18 | OK |
| **TOTAL** | ALL (unpooled) | - | ALL 5 ARMS | **840** | **840** | **648** | **175** | **17** | **0** | - | - | - | - | **OK** |

## 2. Per-Arm Win Rates (Map-Seed Clustered 95% CIs, Strictly Per Named Cohort)

| Cohort | Tier | Metric | n_seeds | M12_base [95% CI] | W2_Arm1_Ctrl [95% CI] | W2_Arm2_Wstrat [95% CI] | W2_Arm3_Deity [95% CI] | W2_Arm4_CRN [95% CI] |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | TrueVic% | 36 | 25.0% [11.1, 38.9] | 30.6% [16.7, 47.2] | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | 27.8% [13.9, 41.7] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | ScoreVic% | 36 | 75.0% [61.1, 88.9] | 66.7% [50.0, 80.6] | 69.4% [52.8, 83.3] | 61.1% [44.4, 75.0] | 72.2% [58.3, 86.1] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | VTS% | 36 | 72.2% [55.6, 86.1] | 66.7% [50.0, 80.6] | 58.3% [41.7, 75.0] | 61.1% [44.4, 77.8] | 66.7% [52.8, 83.3] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Cond TrueVic% | 11/16/12/7/10 | 81.8% [54.5, 100.0] (9/11) | 68.8% [43.8, 87.5] (11/16) | 75.0% [50.0, 100.0] (9/12) | 57.1% [14.3, 85.7] (4/7) | 100.0% [100.0, 100.0] (10/10) |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Score% | 36 | 75.0% [61.1, 88.9] | 69.4% [52.8, 83.3] | 69.4% [52.8, 83.3] | 63.9% [47.2, 77.8] | 69.4% [52.8, 83.3] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | TrueVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | 11.1% [2.8, 22.2] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | 16.7% [5.6, 30.6] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | VTS% | 36 | 0.0% [0.0, 0.0] | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | 13.9% [2.8, 25.0] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Cond TrueVic% | 29/30/26/27/27 | 0.0% [0.0, 0.0] (0/29) | 10.0% [0.0, 23.3] (3/30) | 15.4% [3.8, 30.8] (4/26) | 7.4% [0.0, 18.5] (2/27) | 14.8% [3.7, 29.6] (4/27) |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Score% | 36 | 5.6% [0.0, 13.9] | 11.1% [2.8, 22.2] | 8.3% [0.0, 19.4] | 8.3% [0.0, 19.4] | 16.7% [5.6, 30.6] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | TrueVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | VTS% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Cond TrueVic% | 33/35/32/35/35 | 0.0% [0.0, 0.0] (0/33) | 8.6% [0.0, 20.0] (3/35) | 0.0% [0.0, 0.0] (0/32) | 0.0% [0.0, 0.0] (0/35) | 0.0% [0.0, 0.0] (0/35) |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Score% | 36 | 13.9% [2.8, 25.0] | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | TrueVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] | 27.8% [13.9, 44.4] | 27.8% [13.9, 41.7] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | ScoreVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] | 27.8% [13.9, 44.4] | 27.8% [13.9, 41.7] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | VTS% | 36 | 19.4% [8.3, 33.3] | 36.1% [22.2, 52.8] | 22.2% [8.3, 36.1] | 30.6% [16.7, 47.2] | 30.6% [16.7, 47.2] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Cond TrueVic% | 32/32/31/33/35 | 18.8% [6.2, 31.2] (6/32) | 31.2% [15.6, 46.9] (10/32) | 19.4% [6.5, 32.3] (6/31) | 30.3% [15.2, 45.5] (10/33) | 28.6% [14.3, 42.9] (10/35) |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Score% | 36 | 25.0% [11.1, 41.7] | 33.3% [19.4, 50.0] | 36.1% [22.2, 52.8] | 36.1% [22.2, 52.8] | 38.9% [25.0, 55.6] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | Cond TrueVic% | 24/24/24/24/24 | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | Score% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

## 3. Pairwise Deltas vs `M12_base` (Map-Seed Clustered 95% CIs & Exact McNemar — Per Cohort)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm1_Ctrl - M12_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 30.6% [16.7, 47.2] | +5.6% [-8.3, +22.2] | 36 (5/3) | 0.7266 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm1_Ctrl - M12_base` | ScoreVic% | 36 | 75.0% [61.1, 88.9] | 66.7% [50.0, 80.6] | -8.3% [-27.8, +11.1] | 36 (5/8) | 0.5811 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm1_Ctrl - M12_base` | VTS% | 36 | 72.2% [55.6, 86.1] | 66.7% [50.0, 80.6] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm1_Ctrl - M12_base` | Cond TrueVic% | 7 | 81.8% [54.5, 100.0] | 68.8% [43.8, 87.5] | +14.3% [+0.0, +42.9] | 7 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - M12_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 25.0% [11.1, 38.9] | +0.0% [-16.7, +16.7] | 36 (4/4) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - M12_base` | ScoreVic% | 36 | 75.0% [61.1, 88.9] | 69.4% [52.8, 83.3] | -5.6% [-19.4, +11.1] | 36 (3/5) | 0.7266 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - M12_base` | VTS% | 36 | 72.2% [55.6, 86.1] | 58.3% [41.7, 75.0] | -13.9% [-33.3, +5.6] | 36 (4/9) | 0.2668 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - M12_base` | Cond TrueVic% | 5 | 81.8% [54.5, 100.0] | 75.0% [50.0, 100.0] | +0.0% [+0.0, +0.0] | 5 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - M12_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | -13.9% [-30.6, +0.1] | 36 (2/7) | 0.1797 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - M12_base` | ScoreVic% | 36 | 75.0% [61.1, 88.9] | 61.1% [44.4, 75.0] | -13.9% [-27.8, +0.0] | 36 (1/6) | 0.1250 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - M12_base` | VTS% | 36 | 72.2% [55.6, 86.1] | 61.1% [44.4, 77.8] | -11.1% [-27.8, +2.8] | 36 (2/6) | 0.2891 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - M12_base` | Cond TrueVic% | 3 | 81.8% [54.5, 100.0] | 57.1% [14.3, 85.7] | -33.3% [-100.0, +0.0] | 3 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - M12_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 27.8% [13.9, 41.7] | +2.8% [-13.9, +19.4] | 36 (5/4) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - M12_base` | ScoreVic% | 36 | 75.0% [61.1, 88.9] | 72.2% [58.3, 86.1] | -2.8% [-22.2, +16.7] | 36 (6/7) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - M12_base` | VTS% | 36 | 72.2% [55.6, 86.1] | 66.7% [52.8, 83.3] | -5.6% [-22.2, +11.1] | 36 (4/6) | 0.7539 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - M12_base` | Cond TrueVic% | 5 | 81.8% [54.5, 100.0] | 100.0% [100.0, 100.0] | +0.0% [+0.0, +0.0] | 5 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm1_Ctrl - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm1_Ctrl - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 11.1% [2.8, 22.2] | +8.3% [+0.0, +16.7] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm1_Ctrl - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 11.1% [2.8, 22.2] | +11.1% [+2.8, +22.2] | 36 (4/0) | 0.1250 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm1_Ctrl - M12_base` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 10.0% [0.0, 23.3] | +8.3% [+0.0, +20.8] | 24 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 11.1% [2.8, 22.2] | +11.1% [+2.8, +22.2] | 36 (4/0) | 0.1250 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 11.1% [2.8, 22.2] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 11.1% [2.8, 22.2] | +11.1% [+2.8, +22.2] | 36 (4/0) | 0.1250 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - M12_base` | Cond TrueVic% | 21 | 0.0% [0.0, 0.0] | 15.4% [3.8, 30.8] | +14.3% [+0.0, +28.6] | 21 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - M12_base` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 7.4% [0.0, 18.5] | +4.3% [+0.0, +13.0] | 23 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 11.1% [2.8, 22.2] | +11.1% [+2.8, +22.2] | 36 (4/0) | 0.1250 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 16.7% [5.6, 30.6] | +13.9% [+2.8, +25.0] | 36 (5/0) | 0.0625 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 13.9% [2.8, 25.0] | +13.9% [+2.8, +25.0] | 36 (5/0) | 0.0625 | CI* |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - M12_base` | Cond TrueVic% | 22 | 0.0% [0.0, 0.0] | 14.8% [3.7, 29.6] | +9.1% [+0.0, +22.7] | 22 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm1_Ctrl - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm1_Ctrl - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm1_Ctrl - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm1_Ctrl - M12_base` | Cond TrueVic% | 32 | 0.0% [0.0, 0.0] | 8.6% [0.0, 20.0] | +6.2% [+0.0, +15.6] | 32 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - M12_base` | Cond TrueVic% | 29 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 29 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - M12_base` | Cond TrueVic% | 32 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 32 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - M12_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - M12_base` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - M12_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - M12_base` | Cond TrueVic% | 32 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 32 (0/0) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm1_Ctrl - M12_base` | TrueVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | +11.1% [-5.6, +27.8] | 36 (7/3) | 0.3438 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm1_Ctrl - M12_base` | ScoreVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | +11.1% [-5.6, +27.8] | 36 (7/3) | 0.3438 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm1_Ctrl - M12_base` | VTS% | 36 | 19.4% [8.3, 33.3] | 36.1% [22.2, 52.8] | +16.7% [-2.8, +36.1] | 36 (10/4) | 0.1796 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm1_Ctrl - M12_base` | Cond TrueVic% | 29 | 18.8% [6.2, 31.2] | 31.2% [15.6, 46.9] | +13.8% [-6.9, +34.5] | 29 (7/3) | 0.3438 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - M12_base` | TrueVic% | 36 | 16.7% [5.6, 30.6] | 16.7% [5.6, 30.6] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - M12_base` | ScoreVic% | 36 | 16.7% [5.6, 30.6] | 16.7% [5.6, 30.6] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - M12_base` | VTS% | 36 | 19.4% [8.3, 33.3] | 22.2% [8.3, 36.1] | +2.8% [-13.9, +19.4] | 36 (5/4) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - M12_base` | Cond TrueVic% | 30 | 18.8% [6.2, 31.2] | 19.4% [6.5, 32.3] | +3.3% [-16.7, +23.3] | 30 (5/4) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - M12_base` | TrueVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 44.4] | +11.1% [-5.6, +27.8] | 36 (7/3) | 0.3438 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - M12_base` | ScoreVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 44.4] | +11.1% [-5.6, +27.8] | 36 (7/3) | 0.3438 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - M12_base` | VTS% | 36 | 19.4% [8.3, 33.3] | 30.6% [16.7, 47.2] | +11.1% [-8.3, +30.6] | 36 (8/4) | 0.3877 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - M12_base` | Cond TrueVic% | 29 | 18.8% [6.2, 31.2] | 30.3% [15.2, 45.5] | +17.2% [-3.4, +37.9] | 29 (7/2) | 0.1797 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - M12_base` | TrueVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | +11.1% [-8.3, +30.6] | 36 (8/4) | 0.3877 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - M12_base` | ScoreVic% | 36 | 16.7% [5.6, 30.6] | 27.8% [13.9, 41.7] | +11.1% [-8.3, +30.6] | 36 (8/4) | 0.3877 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - M12_base` | VTS% | 36 | 19.4% [8.3, 33.3] | 30.6% [16.7, 47.2] | +11.1% [-8.3, +30.6] | 36 (8/4) | 0.3877 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - M12_base` | Cond TrueVic% | 31 | 18.8% [6.2, 31.2] | 28.6% [14.3, 42.9] | +12.9% [-6.5, +32.3] | 31 (7/3) | 0.3438 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm1_Ctrl - M12_base` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm1_Ctrl - M12_base` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm1_Ctrl - M12_base` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm1_Ctrl - M12_base` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - M12_base` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - M12_base` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - M12_base` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - M12_base` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - M12_base` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - M12_base` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - M12_base` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - M12_base` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - M12_base` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - M12_base` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - M12_base` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - M12_base` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |

## 4. Pairwise Deltas vs `W2_Arm1_Ctrl` (Wave 2 Treatment Isolation — Per Cohort)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | TrueVic% | 36 | 30.6% [16.7, 47.2] | 25.0% [11.1, 38.9] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | ScoreVic% | 36 | 66.7% [50.0, 80.6] | 69.4% [52.8, 83.3] | +2.8% [-16.7, +22.2] | 36 (7/6) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | VTS% | 36 | 66.7% [50.0, 80.6] | 58.3% [41.7, 75.0] | -8.3% [-25.0, +8.3] | 36 (4/7) | 0.5488 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | Cond TrueVic% | 5 | 68.8% [43.8, 87.5] | 75.0% [50.0, 100.0] | +20.0% [+0.0, +60.0] | 5 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | TrueVic% | 36 | 30.6% [16.7, 47.2] | 11.1% [2.8, 22.2] | -19.4% [-38.9, +0.0] | 36 (3/10) | 0.0923 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | ScoreVic% | 36 | 66.7% [50.0, 80.6] | 61.1% [44.4, 75.0] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | VTS% | 36 | 66.7% [50.0, 80.6] | 61.1% [44.4, 77.8] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | Cond TrueVic% | 3 | 68.8% [43.8, 87.5] | 57.1% [14.3, 85.7] | +33.3% [+0.0, +100.0] | 3 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | TrueVic% | 36 | 30.6% [16.7, 47.2] | 27.8% [13.9, 41.7] | -2.8% [-22.2, +16.7] | 36 (6/7) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | ScoreVic% | 36 | 66.7% [50.0, 80.6] | 72.2% [58.3, 86.1] | +5.6% [-11.1, +22.2] | 36 (6/4) | 0.7539 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | VTS% | 36 | 66.7% [50.0, 80.6] | 66.7% [52.8, 83.3] | +0.0% [-19.4, +19.4] | 36 (6/6) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | Cond TrueVic% | 4 | 68.8% [43.8, 87.5] | 100.0% [100.0, 100.0] | +0.0% [+0.0, +0.0] | 4 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 11.1% [2.8, 22.2] | +2.8% [-5.6, +11.1] | 36 (2/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | ScoreVic% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-11.1, +11.1] | 36 (2/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | VTS% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-11.1, +11.1] | 36 (2/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | Cond TrueVic% | 22 | 10.0% [0.0, 23.3] | 15.4% [3.8, 30.8] | +4.5% [+0.0, +13.6] | 22 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 5.6% [0.0, 13.9] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | ScoreVic% | 36 | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | VTS% | 36 | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | Cond TrueVic% | 24 | 10.0% [0.0, 23.3] | 7.4% [0.0, 18.5] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 11.1% [2.8, 22.2] | +2.8% [-8.3, +16.7] | 36 (3/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | ScoreVic% | 36 | 11.1% [2.8, 22.2] | 16.7% [5.6, 30.6] | +5.6% [-8.3, +19.4] | 36 (4/2) | 0.6875 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | VTS% | 36 | 11.1% [2.8, 22.2] | 13.9% [2.8, 25.0] | +2.8% [-11.1, +16.7] | 36 (4/3) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | Cond TrueVic% | 23 | 10.0% [0.0, 23.3] | 14.8% [3.7, 29.6] | +8.7% [-8.7, +26.1] | 23 (3/1) | 0.6250 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | VTS% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | Cond TrueVic% | 31 | 8.6% [0.0, 20.0] | 0.0% [0.0, 0.0] | -9.7% [-19.4, +0.0] | 31 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | VTS% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | Cond TrueVic% | 34 | 8.6% [0.0, 20.0] | 0.0% [0.0, 0.0] | -8.8% [-20.6, +0.0] | 34 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | VTS% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | Cond TrueVic% | 34 | 8.6% [0.0, 20.0] | 0.0% [0.0, 0.0] | -8.8% [-20.6, +0.0] | 34 (0/3) | 0.2500 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | TrueVic% | 36 | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] | -11.1% [-27.8, +2.8] | 36 (2/6) | 0.2891 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | ScoreVic% | 36 | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] | -11.1% [-27.8, +2.8] | 36 (2/6) | 0.2891 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | VTS% | 36 | 36.1% [22.2, 52.8] | 22.2% [8.3, 36.1] | -13.9% [-30.6, +2.8] | 36 (3/8) | 0.2266 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | Cond TrueVic% | 28 | 31.2% [15.6, 46.9] | 19.4% [6.5, 32.3] | -10.7% [-28.6, +7.1] | 28 (2/5) | 0.4531 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | TrueVic% | 36 | 27.8% [13.9, 41.7] | 27.8% [13.9, 44.4] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | ScoreVic% | 36 | 27.8% [13.9, 41.7] | 27.8% [13.9, 44.4] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | VTS% | 36 | 36.1% [22.2, 52.8] | 30.6% [16.7, 47.2] | -5.6% [-22.2, +11.1] | 36 (4/6) | 0.7539 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | Cond TrueVic% | 30 | 31.2% [15.6, 46.9] | 30.3% [15.2, 45.5] | +0.0% [-20.0, +20.0] | 30 (4/4) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | TrueVic% | 36 | 27.8% [13.9, 41.7] | 27.8% [13.9, 41.7] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | ScoreVic% | 36 | 27.8% [13.9, 41.7] | 27.8% [13.9, 41.7] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | VTS% | 36 | 36.1% [22.2, 52.8] | 30.6% [16.7, 47.2] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | Cond TrueVic% | 31 | 31.2% [15.6, 46.9] | 28.6% [14.3, 42.9] | -3.2% [-22.6, +16.1] | 31 (4/5) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat - W2_Arm1_Ctrl` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity - W2_Arm1_Ctrl` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN - W2_Arm1_Ctrl` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |

## 5. Survival, Capital-Fall & T100 Real-Empire Diagnostics (Highlighting Deity Probe)

| Cohort | Arm | SurvT150% | SurvT250% | AliveEnd% | CapFell% | Med CapFall | Med Elim | T100 Cities | T100 Wrk | T100 Prod | Wonders | Caps/Lost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `M12_base` | 100.0% | 100.0% | 97.2% | 2.8% | 362.0 | 370.0 | 2.8 | 1.1 | 23.9 | 20.6 | 3.2/0.2 |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm1_Ctrl` | 100.0% | 100.0% | 100.0% | 0.0% | n/a | n/a | 2.6 | 1.1 | 22.4 | 20.0 | 2.1/0.3 |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm2_Wstrat` | 100.0% | 100.0% | 97.2% | 2.8% | 363.0 | 369.0 | 3.1 | 1.8 | 27.1 | 19.3 | 2.6/0.6 |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm3_Deity` | 100.0% | 100.0% | 100.0% | 0.0% | n/a | n/a | 2.4 | 1.0 | 21.4 | 19.6 | 2.4/0.1 |
| `Ancient_Solo1v5_Fair_T600` | `W2_Arm4_CRN` | 100.0% | 100.0% | 100.0% | 0.0% | n/a | n/a | 2.9 | 1.0 | 23.7 | 21.0 | 2.6/0.1 |
| `Ancient_Solo1v5_King100_T600` | `M12_base` | 100.0% | 80.6% | 50.0% | 61.1% | 333.0 | 323.0 | 2.6 | 1.0 | 20.4 | 4.9 | 0.3/2.3 |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm1_Ctrl` | 100.0% | 83.3% | 63.9% | 55.6% | 325.0 | 331.5 | 2.6 | 1.1 | 20.1 | 7.4 | 0.7/1.9 |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm2_Wstrat` | 100.0% | 86.1% | 58.3% | 52.8% | 321.0 | 322.5 | 2.7 | 1.4 | 21.2 | 6.8 | 0.2/2.0 |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm3_Deity` | 97.2% | 91.7% | 52.8% | 55.6% | 316.0 | 328.5 | 2.6 | 1.1 | 19.7 | 7.0 | 0.4/2.1 |
| `Ancient_Solo1v5_King100_T600` | `W2_Arm4_CRN` | 100.0% | 86.1% | 44.4% | 63.9% | 311.0 | 338.0 | 2.5 | 1.0 | 19.2 | 6.7 | 0.7/2.4 |
| `Ancient_Solo1v5_Emp100_T600` | `M12_base` | 94.4% | 69.4% | 52.8% | 63.9% | 203.0 | 242.0 | 2.6 | 0.9 | 19.1 | 5.9 | 0.2/2.0 |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm1_Ctrl` | 91.7% | 69.4% | 47.2% | 66.7% | 252.0 | 267.0 | 2.4 | 0.9 | 18.9 | 5.1 | 0.1/2.1 |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm2_Wstrat` | 97.2% | 72.2% | 33.3% | 75.0% | 219.0 | 288.0 | 2.8 | 1.2 | 20.4 | 3.7 | 0.1/2.6 |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm3_Deity` | 91.7% | 69.4% | 47.2% | 80.6% | 290.0 | 286.0 | 2.6 | 0.9 | 18.7 | 2.8 | 0.2/2.9 |
| `Ancient_Solo1v5_Emp100_T600` | `W2_Arm4_CRN` | 94.4% | 63.9% | 41.7% | 75.0% | 188.0 | 227.0 | 2.8 | 1.0 | 20.4 | 3.4 | 0.1/2.5 |
| `Ren_Solo1v5_King100_T300` | `M12_base` | 100.0% | 66.7% | 63.9% | 44.4% | 186.0 | 210.5 | 4.1 | 1.9 | 47.8 | 4.2 | 0.0/2.5 |
| `Ren_Solo1v5_King100_T300` | `W2_Arm1_Ctrl` | 94.4% | 72.2% | 72.2% | 36.1% | 179.0 | 188.0 | 4.7 | 3.1 | 62.9 | 5.8 | 0.1/2.2 |
| `Ren_Solo1v5_King100_T300` | `W2_Arm2_Wstrat` | 100.0% | 72.2% | 72.2% | 36.1% | 193.0 | 214.0 | 5.1 | 3.2 | 69.5 | 5.6 | 0.1/2.5 |
| `Ren_Solo1v5_King100_T300` | `W2_Arm3_Deity` | 94.4% | 61.1% | 58.3% | 41.7% | 165.0 | 183.0 | 4.8 | 3.0 | 58.4 | 4.7 | 0.1/2.7 |
| `Ren_Solo1v5_King100_T300` | `W2_Arm4_CRN` | 100.0% | 86.1% | 80.6% | 27.8% | 181.0 | 191.0 | 4.8 | 3.0 | 61.5 | 6.3 | 0.1/1.7 |
| `Ancient_Solo1v5_Deity100_T420` | `M12_base` | 58.3% | 16.7% | 12.5% | 100.0% | 150.0 | 157.5 | 1.8 | 0.6 | 14.5 | 0.1 | 0.2/2.5 |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm1_Ctrl` | 50.0% | 16.7% | 25.0% | 91.7% | 116.5 | 129.0 | 1.7 | 0.7 | 13.2 | 0.4 | 0.2/2.3 |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm2_Wstrat` | 54.2% | 16.7% | 20.8% | 95.8% | 146.0 | 153.0 | 1.8 | 1.1 | 15.1 | 0.2 | 0.3/2.4 |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm3_Deity` | 45.8% | 16.7% | 33.3% | 95.8% | 142.0 | 140.0 | 1.8 | 0.8 | 14.0 | 0.2 | 0.3/2.3 |
| `Ancient_Solo1v5_Deity100_T420` | `W2_Arm4_CRN` | 50.0% | 12.5% | 20.8% | 100.0% | 113.5 | 154.5 | 1.7 | 0.8 | 13.0 | 0.1 | 0.4/2.5 |

## 6. Loaded 6-Brain Verification (`W_strat` `d_strat` Header Audit)

| Arm | Major | Tactical (`d_strat`) | Diplo (`d_strat`) | Civics | CS | Barb |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M12_base` | 4179KB | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W2_Arm1_Ctrl` | 4179KB | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W2_Arm2_Wstrat` | 4179KB | 127KB (d=32) | 107KB (d=32) | 58KB | 56KB | 35KB |
| `W2_Arm3_Deity` | 4179KB | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W2_Arm4_CRN` | 4179KB | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
