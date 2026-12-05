# Wave 3 5-Way Matched Certified Evaluation Report

- **Arms (5):** `M13_base` (M13) vs `W3_ArmA_V3Cal` (A) vs `W3_ArmB_MLP0` (B) vs `W3_ArmC_TF2_s1` (C) vs `W3_ArmD_TF2_s2` (D)
- **Binary:** `/home/guido/civ5-work/bin/civ5-headless-v4-pgo-avx2-v2`
- **Generated:** 2026-12-04T23:38:18Z
- **Accounting:** **PASS (100% scheduled == counted)** — `840/840` games across `20` shards (WARNING: 2 missing/crashed games)
- **Terminal Breakdown:** `engine_victory=617` | `time_victory=205` | `external_cutoff=16` | `missing=2`
- **Metrics:** `TrueVic%` (engine victory), `ScoreVic%` (TrueVic + TimeVic), `VTS%` (Wave 9A solvency-gated), `Cond TrueVic%`, `Score%` (final-turn score leader), `Med VicTurn`, `Med CapFall`.
- **Stats:** 5000 map-seed clustered bootstrap reps (alpha=0.05), exact two-sided McNemar test on matched `(map, seed, seat)` pairs. **Strictly separated cohorts — Ancient and Renaissance are NEVER pooled.**

## 1. 100% Outcome Accounting, Median VicTurn / CapFall & Victory Breakdown (Per Cohort x Arm)

| Cohort | Era | Turns | Arm | Sched | Counted | EngVic | TimeVic | ExtCut | Missing | Med EndTurn | Med VicTurn | Med CapFall (k/n) | Victory Breakdown | Check |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- | :---: |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `M13_base` | 36 | 36 | 14 | 22 | 0 | 0 | 500.0 | 485.0 (NN:490.0) | 370.0 (2/36) | Diplomatic:6, Space Race:8, Time:22 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W3_ArmA_V3Cal` | 36 | 36 | 4 | 32 | 0 | 0 | 500.0 | 492.0 (NN:492.0) | 432.0 (5/36) | Diplomatic:2, Space Race:2, Time:32 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W3_ArmB_MLP0` | 36 | 36 | 7 | 29 | 0 | 0 | 500.0 | 477.0 (NN:483.0) | 373.0 (3/36) | Diplomatic:4, Space Race:3, Time:29 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W3_ArmC_TF2_s1` | 36 | 36 | 10 | 26 | 0 | 0 | 500.0 | 487.5 (NN:489.5) | 375.5 (2/36) | Diplomatic:7, Space Race:3, Time:26 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `W3_ArmD_TF2_s2` | 36 | 36 | 5 | 31 | 0 | 0 | 500.0 | 491.0 (NN:490.0) | 373.0 (3/36) | Diplomatic:3, Space Race:2, Time:31 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `M13_base` | 36 | 36 | 22 | 14 | 0 | 0 | 483.5 | 466.5 (NN:471.0) | 313.0 (22/36) | Cultural:1, Diplomatic:9, Space Race:12, Time:14 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmA_V3Cal` | 36 | 36 | 24 | 12 | 0 | 0 | 481.0 | 464.0 | 283.0 (26/36) | Diplomatic:12, Domination:2, Space Race:10, Time:12 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmB_MLP0` | 36 | 36 | 24 | 12 | 0 | 0 | 481.5 | 465.5 | 271.0 (21/36) | Diplomatic:15, Space Race:9, Time:12 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmC_TF2_s1` | 36 | 36 | 22 | 14 | 0 | 0 | 484.0 | 465.0 (NN:471.0) | 311.5 (22/36) | Cultural:1, Diplomatic:9, Domination:1, Space Race:11, Time:14 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmD_TF2_s2` | 36 | 36 | 30 | 6 | 0 | 0 | 473.5 | 463.0 (NN:483.0) | 285.0 (24/36) | Diplomatic:18, Domination:2, Space Race:10, Time:6 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `M13_base` | 36 | 36 | 36 | 0 | 0 | 0 | 435.0 | 435.0 | 277.0 (28/36) | Cultural:1, Diplomatic:15, Domination:3, Space Race:17 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmA_V3Cal` | 36 | 36 | 35 | 1 | 0 | 0 | 445.0 | 444.0 | 276.5 (32/36) | Cultural:3, Diplomatic:10, Domination:4, Space Race:18, Time:1 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmB_MLP0` | 36 | 36 | 35 | 1 | 0 | 0 | 449.0 | 447.0 (NN:444.0) | 272.0 (27/36) | Diplomatic:9, Domination:2, Space Race:24, Time:1 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmC_TF2_s1` | 36 | 36 | 33 | 3 | 0 | 0 | 440.0 | 431.0 (NN:478.0) | 295.0 (31/36) | Cultural:3, Diplomatic:8, Domination:3, Space Race:19, Time:3 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `W3_ArmD_TF2_s2` | 36 | 36 | 34 | 2 | 0 | 0 | 439.5 | 438.0 | 240.0 (29/36) | Diplomatic:10, Domination:4, Space Race:20, Time:2 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `M13_base` | 36 | 36 | 31 | 0 | 5 | 0 | 259.5 | 252.0 (NN:237.0) | 159.0 (8/36) | Diplomatic:7, ExternalCutoff:5, Space Race:24 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W3_ArmA_V3Cal` | 36 | 36 | 33 | 0 | 3 | 0 | 251.5 | 248.0 (NN:237.0) | 203.0 (11/36) | Diplomatic:7, ExternalCutoff:3, Space Race:26 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W3_ArmB_MLP0` | 36 | 36 | 35 | 0 | 1 | 0 | 253.5 | 253.0 (NN:240.5) | 162.0 (11/36) | Diplomatic:9, ExternalCutoff:1, Space Race:26 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W3_ArmC_TF2_s1` | 36 | 36 | 34 | 0 | 2 | 0 | 253.0 | 251.0 (NN:251.0) | 179.5 (14/36) | Diplomatic:6, ExternalCutoff:2, Space Race:28 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `W3_ArmD_TF2_s2` | 36 | 36 | 31 | 0 | 5 | 0 | 260.5 | 260.0 (NN:235.0) | 211.5 (16/36) | Diplomatic:8, ExternalCutoff:5, Space Race:23 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `M13_base` | 24 | 24 | 23 | 0 | 0 | 1 | 339.0 | 339.0 | 111.0 (21/23) | Cultural:2, Diplomatic:2, Missing:1, Space Race:19 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W3_ArmA_V3Cal` | 24 | 24 | 24 | 0 | 0 | 0 | 339.5 | 339.5 | 144.0 (23/24) | Cultural:1, Diplomatic:1, Domination:2, Space Race:20 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W3_ArmB_MLP0` | 24 | 24 | 24 | 0 | 0 | 0 | 333.0 | 333.0 | 117.5 (24/24) | Diplomatic:3, Domination:6, Space Race:15 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W3_ArmC_TF2_s1` | 24 | 24 | 24 | 0 | 0 | 0 | 336.5 | 336.5 | 106.0 (22/24) | Cultural:1, Diplomatic:4, Domination:1, Space Race:18 | OK |
| `Ancient_Solo1v5_Deity100_T420` | `ERA_ANCIENT` | 420 | `W3_ArmD_TF2_s2` | 24 | 24 | 23 | 0 | 0 | 1 | 334.0 | 334.0 | 100.0 (23/23) | Cultural:2, Diplomatic:4, Domination:2, Missing:1, Space Race:15 | OK |
| **TOTAL** | ALL (unpooled) | - | ALL 5 ARMS | **840** | **840** | **617** | **205** | **16** | **2** | - | - | - | - | **OK** |

## 2. Per-Arm Win Rates (Map-Seed Clustered 95% CIs, Strictly Per Named Cohort)

| Cohort | Tier | Metric | n_seeds | M13_base [95% CI] | W3_ArmA_V3Cal [95% CI] | W3_ArmB_MLP0 [95% CI] | W3_ArmC_TF2_s1 [95% CI] | W3_ArmD_TF2_s2 [95% CI] |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | TrueVic% | 36 | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | 8.3% [0.0, 16.7] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | ScoreVic% | 36 | 50.0% [33.3, 66.7] | 58.3% [41.7, 75.0] | 61.1% [44.4, 77.8] | 47.2% [30.6, 63.9] | 58.3% [41.7, 75.0] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | VTS% | 36 | 58.3% [41.7, 75.0] | 52.8% [36.1, 69.4] | 58.3% [41.7, 75.0] | 44.4% [27.8, 61.1] | 52.8% [36.1, 69.4] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Cond TrueVic% | 14/4/7/10/5 | 64.3% [35.7, 85.7] (9/14) | 100.0% [100.0, 100.0] (4/4) | 57.1% [28.6, 85.7] (4/7) | 40.0% [10.0, 70.0] (4/10) | 60.0% [20.0, 100.0] (3/5) |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Score% | 36 | 55.6% [38.9, 72.2] | 58.3% [41.7, 75.0] | 63.9% [47.2, 80.6] | 55.6% [38.9, 72.2] | 61.1% [44.4, 77.8] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | TrueVic% | 36 | 5.6% [0.0, 13.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | 5.6% [0.0, 13.9] | 8.3% [0.0, 19.4] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | VTS% | 36 | 11.1% [2.8, 22.2] | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Cond TrueVic% | 22/24/24/22/30 | 9.1% [0.0, 22.7] (2/22) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 4.5% [0.0, 13.6] (1/22) | 6.7% [0.0, 16.7] (2/30) |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Score% | 36 | 13.9% [2.8, 25.0] | 5.6% [0.0, 13.9] | 13.9% [2.8, 25.0] | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Cond TrueVic% | 36/35/35/33/34 | 0.0% [0.0, 0.0] (0/36) | 0.0% [0.0, 0.0] (0/35) | 5.7% [0.0, 14.3] (2/35) | 3.0% [0.0, 9.1] (1/33) | 0.0% [0.0, 0.0] (0/34) |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Score% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | TrueVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | VTS% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | 25.0% [11.1, 38.9] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Cond TrueVic% | 31/33/35/34/31 | 54.8% [38.7, 71.0] (17/31) | 45.5% [27.3, 63.6] (15/33) | 45.7% [28.6, 62.9] (16/35) | 44.1% [29.4, 61.8] (15/34) | 22.6% [9.7, 38.7] (7/31) |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Score% | 36 | 41.7% [25.0, 58.3] | 52.8% [36.1, 69.4] | 50.0% [33.3, 66.7] | 36.1% [19.4, 52.8] | 36.1% [19.4, 52.8] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | TrueVic% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | ScoreVic% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | VTS% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | Cond TrueVic% | 23/24/24/24/23 | 0.0% [0.0, 0.0] (0/23) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/24) | 0.0% [0.0, 0.0] (0/23) |
| `Ancient_Solo1v5_Deity100_T420` | DEITY_PROBE | Score% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

## 3A. Pairwise Deltas vs `M13_base` (Total Gain — Map-Seed Clustered 95% CIs & Exact McNemar)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal - M13_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | -13.9% [-30.6, +2.8] | 36 (2/7) | 0.1797 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal - M13_base` | ScoreVic% | 36 | 50.0% [33.3, 66.7] | 58.3% [41.7, 75.0] | +8.3% [-13.9, +30.6] | 36 (9/6) | 0.6072 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal - M13_base` | VTS% | 36 | 58.3% [41.7, 75.0] | 52.8% [36.1, 69.4] | -5.6% [-27.8, +16.7] | 36 (7/9) | 0.8036 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal - M13_base` | Cond TrueVic% | 3 | 64.3% [35.7, 85.7] | 100.0% [100.0, 100.0] | +33.3% [+0.0, +100.0] | 3 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - M13_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | -13.9% [-30.6, +2.8] | 36 (3/8) | 0.2266 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - M13_base` | ScoreVic% | 36 | 50.0% [33.3, 66.7] | 61.1% [44.4, 77.8] | +11.1% [-8.3, +30.6] | 36 (9/5) | 0.4240 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - M13_base` | VTS% | 36 | 58.3% [41.7, 75.0] | 58.3% [41.7, 75.0] | +0.0% [-22.2, +22.2] | 36 (8/8) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - M13_base` | Cond TrueVic% | 5 | 64.3% [35.7, 85.7] | 57.1% [28.6, 85.7] | +20.0% [-40.0, +80.0] | 5 (2/1) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - M13_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 11.1% [2.8, 22.2] | -13.9% [-25.0, -2.8] | 36 (0/5) | 0.0625 | CI* |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - M13_base` | ScoreVic% | 36 | 50.0% [33.3, 66.7] | 47.2% [30.6, 63.9] | -2.8% [-22.2, +16.7] | 36 (6/7) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - M13_base` | VTS% | 36 | 58.3% [41.7, 75.0] | 44.4% [27.8, 61.1] | -13.9% [-36.1, +8.3] | 36 (6/11) | 0.3323 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - M13_base` | Cond TrueVic% | 5 | 64.3% [35.7, 85.7] | 40.0% [10.0, 70.0] | +0.0% [+0.0, +0.0] | 5 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - M13_base` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 8.3% [0.0, 16.7] | -16.7% [-30.6, -5.6] | 36 (0/6) | 0.0312 | CI*+p* |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - M13_base` | ScoreVic% | 36 | 50.0% [33.3, 66.7] | 58.3% [41.7, 75.0] | +8.3% [-8.3, +25.0] | 36 (7/4) | 0.5488 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - M13_base` | VTS% | 36 | 58.3% [41.7, 75.0] | 52.8% [36.1, 69.4] | -5.6% [-25.0, +11.1] | 36 (5/7) | 0.7744 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - M13_base` | Cond TrueVic% | 3 | 64.3% [35.7, 85.7] | 60.0% [20.0, 100.0] | +0.0% [+0.0, +0.0] | 3 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal - M13_base` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 0.0% [0.0, 0.0] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal - M13_base` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal - M13_base` | VTS% | 36 | 11.1% [2.8, 22.2] | 2.8% [0.0, 8.3] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal - M13_base` | Cond TrueVic% | 15 | 9.1% [0.0, 22.7] | 0.0% [0.0, 0.0] | -6.7% [-20.0, +0.0] | 15 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - M13_base` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 0.0% [0.0, 0.0] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - M13_base` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 5.6% [0.0, 13.9] | -2.8% [-13.9, +5.6] | 36 (1/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - M13_base` | VTS% | 36 | 11.1% [2.8, 22.2] | 2.8% [0.0, 8.3] | -8.3% [-19.4, +2.8] | 36 (1/4) | 0.3750 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - M13_base` | Cond TrueVic% | 17 | 9.1% [0.0, 22.7] | 0.0% [0.0, 0.0] | -11.8% [-29.4, +0.0] | 17 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - M13_base` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - M13_base` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 5.6% [0.0, 13.9] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - M13_base` | VTS% | 36 | 11.1% [2.8, 22.2] | 2.8% [0.0, 8.3] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - M13_base` | Cond TrueVic% | 14 | 9.1% [0.0, 22.7] | 4.5% [0.0, 13.6] | +0.0% [+0.0, +0.0] | 14 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - M13_base` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 5.6% [0.0, 13.9] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - M13_base` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 8.3% [0.0, 19.4] | +0.0% [-8.3, +8.3] | 36 (1/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - M13_base` | VTS% | 36 | 11.1% [2.8, 22.2] | 8.3% [0.0, 19.4] | -2.8% [-13.9, +5.6] | 36 (1/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - M13_base` | Cond TrueVic% | 18 | 9.1% [0.0, 22.7] | 6.7% [0.0, 16.7] | +0.0% [+0.0, +0.0] | 18 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal - M13_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal - M13_base` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal - M13_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal - M13_base` | Cond TrueVic% | 35 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 35 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - M13_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - M13_base` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - M13_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - M13_base` | Cond TrueVic% | 35 | 0.0% [0.0, 0.0] | 5.7% [0.0, 14.3] | +5.7% [+0.0, +14.3] | 35 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - M13_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - M13_base` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - M13_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - M13_base` | Cond TrueVic% | 33 | 0.0% [0.0, 0.0] | 3.0% [0.0, 9.1] | +3.0% [+0.0, +9.1] | 33 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - M13_base` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - M13_base` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - M13_base` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - M13_base` | Cond TrueVic% | 34 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 34 (0/0) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal - M13_base` | TrueVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal - M13_base` | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal - M13_base` | VTS% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal - M13_base` | Cond TrueVic% | 29 | 54.8% [38.7, 71.0] | 45.5% [27.3, 63.6] | +0.0% [-20.7, +20.7] | 29 (5/5) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - M13_base` | TrueVic% | 36 | 47.2% [30.6, 63.9] | 44.4% [27.8, 61.1] | -2.8% [-27.8, +22.2] | 36 (10/11) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - M13_base` | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 44.4% [27.8, 61.1] | -2.8% [-27.8, +22.2] | 36 (10/11) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - M13_base` | VTS% | 36 | 47.2% [30.6, 63.9] | 44.4% [27.8, 61.1] | -2.8% [-27.8, +22.2] | 36 (10/11) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - M13_base` | Cond TrueVic% | 30 | 54.8% [38.7, 71.0] | 45.7% [28.6, 62.9] | -3.3% [-30.0, +26.7] | 30 (9/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - M13_base` | TrueVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - M13_base` | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - M13_base` | VTS% | 36 | 47.2% [30.6, 63.9] | 41.7% [25.0, 58.3] | -5.6% [-25.0, +13.9] | 36 (6/8) | 0.7905 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - M13_base` | Cond TrueVic% | 30 | 54.8% [38.7, 71.0] | 44.1% [29.4, 61.8] | -6.7% [-30.0, +16.7] | 30 (5/7) | 0.7744 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - M13_base` | TrueVic% | 36 | 47.2% [30.6, 63.9] | 19.4% [8.3, 33.3] | -27.8% [-44.5, -8.3] | 36 (2/12) | 0.0129 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - M13_base` | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 19.4% [8.3, 33.3] | -27.8% [-44.5, -8.3] | 36 (2/12) | 0.0129 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - M13_base` | VTS% | 36 | 47.2% [30.6, 63.9] | 25.0% [11.1, 38.9] | -22.2% [-41.7, -2.8] | 36 (3/11) | 0.0574 | CI* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - M13_base` | Cond TrueVic% | 27 | 54.8% [38.7, 71.0] | 22.6% [9.7, 38.7] | -29.6% [-51.9, -7.4] | 27 (2/10) | 0.0386 | CI*+p* |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal - M13_base` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal - M13_base` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal - M13_base` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal - M13_base` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - M13_base` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - M13_base` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - M13_base` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - M13_base` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - M13_base` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - M13_base` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - M13_base` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - M13_base` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - M13_base` | TrueVic% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 22 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - M13_base` | ScoreVic% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 22 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - M13_base` | VTS% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 22 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - M13_base` | Cond TrueVic% | 22 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 22 (0/0) | 1.0000 | - |

## 3B. Pairwise Deltas vs `W3_ArmA_V3Cal` (Isolating Richer Entity Observations + Architecture Above HookCal)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-13.9, +13.9] | 36 (3/3) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 58.3% [41.7, 75.0] | 61.1% [44.4, 77.8] | +2.8% [-19.4, +25.0] | 36 (8/7) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | VTS% | 36 | 52.8% [36.1, 69.4] | 58.3% [41.7, 75.0] | +5.6% [-13.9, +25.0] | 36 (8/6) | 0.7905 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | Cond TrueVic% | 1 | 100.0% [100.0, 100.0] | 57.1% [28.6, 85.7] | +0.0% [+0.0, +0.0] | 1 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-13.9, +13.9] | 36 (3/3) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 58.3% [41.7, 75.0] | 47.2% [30.6, 63.9] | -11.1% [-30.6, +8.3] | 36 (5/9) | 0.4240 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | VTS% | 36 | 52.8% [36.1, 69.4] | 44.4% [27.8, 61.1] | -8.3% [-27.8, +11.1] | 36 (5/8) | 0.5811 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | Cond TrueVic% | 1 | 100.0% [100.0, 100.0] | 40.0% [10.0, 70.0] | +0.0% [+0.0, +0.0] | 1 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 8.3% [0.0, 16.7] | -2.8% [-16.7, +8.3] | 36 (2/3) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 58.3% [41.7, 75.0] | 58.3% [41.7, 75.0] | +0.0% [-16.7, +16.7] | 36 (5/5) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | VTS% | 36 | 52.8% [36.1, 69.4] | 52.8% [36.1, 69.4] | +0.0% [-22.2, +22.2] | 36 (8/8) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | Cond TrueVic% | 1 | 100.0% [100.0, 100.0] | 60.0% [20.0, 100.0] | +0.0% [+0.0, +0.0] | 1 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | +2.8% [-5.6, +13.9] | 36 (2/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [-8.3, +8.3] | 36 (1/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | Cond TrueVic% | 14 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 14 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | Cond TrueVic% | 17 | 0.0% [0.0, 0.0] | 4.5% [0.0, 13.6] | +0.0% [+0.0, +0.0] | 17 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | VTS% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 6.7% [0.0, 16.7] | +4.3% [+0.0, +13.0] | 23 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | VTS% | 36 | 0.0% [0.0, 0.0] | 8.3% [0.0, 19.4] | +8.3% [+0.0, +19.4] | 36 (3/0) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | Cond TrueVic% | 35 | 0.0% [0.0, 0.0] | 5.7% [0.0, 14.3] | +5.7% [+0.0, +14.3] | 35 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | VTS% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | Cond TrueVic% | 32 | 0.0% [0.0, 0.0] | 3.0% [0.0, 9.1] | +3.1% [+0.0, +9.4] | 32 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | VTS% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | Cond TrueVic% | 33 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 33 (0/0) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | TrueVic% | 36 | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | +2.8% [-19.4, +27.8] | 36 (11/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | +2.8% [-19.4, +27.8] | 36 (11/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | VTS% | 36 | 41.7% [25.0, 58.3] | 44.4% [27.8, 61.1] | +2.8% [-19.4, +27.8] | 36 (11/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | Cond TrueVic% | 32 | 45.5% [27.3, 63.6] | 45.7% [28.6, 62.9] | -3.1% [-31.2, +21.9] | 32 (9/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | TrueVic% | 36 | 41.7% [25.0, 58.3] | 41.7% [25.0, 58.3] | +0.0% [-19.4, +19.4] | 36 (6/6) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 41.7% [25.0, 58.3] | 41.7% [25.0, 58.3] | +0.0% [-19.4, +19.4] | 36 (6/6) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | VTS% | 36 | 41.7% [25.0, 58.3] | 41.7% [25.0, 58.3] | +0.0% [-19.4, +19.4] | 36 (6/6) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | Cond TrueVic% | 33 | 45.5% [27.3, 63.6] | 44.1% [29.4, 61.8] | +0.0% [-21.2, +21.2] | 33 (6/6) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | TrueVic% | 36 | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] | -22.2% [-38.9, -5.6] | 36 (2/10) | 0.0386 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | ScoreVic% | 36 | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] | -22.2% [-38.9, -5.6] | 36 (2/10) | 0.0386 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | VTS% | 36 | 41.7% [25.0, 58.3] | 25.0% [11.1, 38.9] | -16.7% [-33.3, +2.8] | 36 (3/9) | 0.1460 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | Cond TrueVic% | 29 | 45.5% [27.3, 63.6] | 22.6% [9.7, 38.7] | -17.2% [-34.5, +3.4] | 29 (2/7) | 0.1797 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0 - W3_ArmA_V3Cal` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmA_V3Cal` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmA_V3Cal` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |

## 3C. Pairwise Deltas vs `W3_ArmB_MLP0` (2-Layer Entity Transformer Relational Attention Above 0-Layer Entity MLP) & Seed Reproducibility (`W3_ArmD_TF2_s2` vs `W3_ArmC_TF2_s1`)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-16.7, +13.9] | 36 (4/4) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | ScoreVic% | 36 | 61.1% [44.4, 77.8] | 47.2% [30.6, 63.9] | -13.9% [-36.1, +8.3] | 36 (6/11) | 0.3323 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | VTS% | 36 | 58.3% [41.7, 75.0] | 44.4% [27.8, 61.1] | -13.9% [-36.1, +8.3] | 36 (6/11) | 0.3323 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | Cond TrueVic% | 2 | 57.1% [28.6, 85.7] | 40.0% [10.0, 70.0] | -50.0% [-100.0, +0.0] | 2 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 8.3% [0.0, 16.7] | -2.8% [-16.7, +11.1] | 36 (3/4) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | ScoreVic% | 36 | 61.1% [44.4, 77.8] | 58.3% [41.7, 75.0] | -2.8% [-25.0, +19.4] | 36 (7/8) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | VTS% | 36 | 58.3% [41.7, 75.0] | 52.8% [36.1, 69.4] | -5.6% [-25.0, +13.9] | 36 (5/7) | 0.7744 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | Cond TrueVic% | 1 | 57.1% [28.6, 85.7] | 60.0% [20.0, 100.0] | -100.0% [-100.0, -100.0] | 1 (0/1) | 1.0000 | CI* |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 8.3% [0.0, 16.7] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | ScoreVic% | 36 | 47.2% [30.6, 63.9] | 58.3% [41.7, 75.0] | +11.1% [-8.3, +30.6] | 36 (8/4) | 0.3877 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | VTS% | 36 | 44.4% [27.8, 61.1] | 52.8% [36.1, 69.4] | +8.3% [-8.3, +27.8] | 36 (7/4) | 0.5488 | - |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | Cond TrueVic% | 3 | 40.0% [10.0, 70.0] | 60.0% [20.0, 100.0] | +0.0% [+0.0, +0.0] | 3 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 2.8% [0.0, 8.3] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | ScoreVic% | 36 | 5.6% [0.0, 13.9] | 5.6% [0.0, 13.9] | +0.0% [-11.1, +11.1] | 36 (2/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [-8.3, +8.3] | 36 (1/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | Cond TrueVic% | 17 | 0.0% [0.0, 0.0] | 4.5% [0.0, 13.6] | +5.9% [+0.0, +17.6] | 17 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 5.6% [0.0, 13.9] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | ScoreVic% | 36 | 5.6% [0.0, 13.9] | 8.3% [0.0, 19.4] | +2.8% [-8.3, +13.9] | 36 (3/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | VTS% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [-5.6, +16.7] | 36 (3/1) | 0.6250 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | Cond TrueVic% | 21 | 0.0% [0.0, 0.0] | 6.7% [0.0, 16.7] | +9.5% [+0.0, +23.8] | 21 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | ScoreVic% | 36 | 5.6% [0.0, 13.9] | 8.3% [0.0, 19.4] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | VTS% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | Cond TrueVic% | 20 | 4.5% [0.0, 13.6] | 6.7% [0.0, 16.7] | +0.0% [+0.0, +0.0] | 20 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | VTS% | 36 | 8.3% [0.0, 19.4] | 2.8% [0.0, 8.3] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | Cond TrueVic% | 32 | 5.7% [0.0, 14.3] | 3.0% [0.0, 9.1] | -3.1% [-9.4, +0.0] | 32 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | TrueVic% | 36 | 5.6% [0.0, 13.9] | 0.0% [0.0, 0.0] | -5.6% [-13.9, +0.0] | 36 (0/2) | 0.5000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | ScoreVic% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | VTS% | 36 | 8.3% [0.0, 19.4] | 0.0% [0.0, 0.0] | -8.3% [-19.4, +0.0] | 36 (0/3) | 0.2500 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | Cond TrueVic% | 33 | 5.7% [0.0, 14.3] | 0.0% [0.0, 0.0] | -3.0% [-9.1, +0.0] | 33 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | ScoreVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | VTS% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | Cond TrueVic% | 31 | 3.0% [0.0, 9.1] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 31 (0/0) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | TrueVic% | 36 | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | -2.8% [-27.8, +19.4] | 36 (9/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | ScoreVic% | 36 | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | -2.8% [-27.8, +19.4] | 36 (9/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | VTS% | 36 | 44.4% [27.8, 61.1] | 41.7% [25.0, 58.3] | -2.8% [-27.8, +19.4] | 36 (9/10) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | Cond TrueVic% | 33 | 45.7% [28.6, 62.9] | 44.1% [29.4, 61.8] | +3.0% [-21.2, +27.3] | 33 (9/8) | 1.0000 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | TrueVic% | 36 | 44.4% [27.8, 61.1] | 19.4% [8.3, 33.3] | -25.0% [-44.4, -2.8] | 36 (4/13) | 0.0490 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | ScoreVic% | 36 | 44.4% [27.8, 61.1] | 19.4% [8.3, 33.3] | -25.0% [-44.4, -2.8] | 36 (4/13) | 0.0490 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | VTS% | 36 | 44.4% [27.8, 61.1] | 25.0% [11.1, 38.9] | -19.4% [-41.7, +2.8] | 36 (5/12) | 0.1435 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | Cond TrueVic% | 30 | 45.7% [28.6, 62.9] | 22.6% [9.7, 38.7] | -23.3% [-46.7, +3.3] | 30 (4/11) | 0.1185 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | TrueVic% | 36 | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] | -22.2% [-38.9, -5.6] | 36 (1/9) | 0.0215 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | ScoreVic% | 36 | 41.7% [25.0, 58.3] | 19.4% [8.3, 33.3] | -22.2% [-38.9, -5.6] | 36 (1/9) | 0.0215 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | VTS% | 36 | 41.7% [25.0, 58.3] | 25.0% [11.1, 38.9] | -16.7% [-33.3, +0.0] | 36 (2/8) | 0.1094 | - |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | Cond TrueVic% | 30 | 44.1% [29.4, 61.8] | 22.6% [9.7, 38.7] | -20.0% [-36.7, -3.3] | 30 (1/7) | 0.0703 | CI* |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | ScoreVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | VTS% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1 - W3_ArmB_MLP0` | Cond TrueVic% | 24 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 24 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmB_MLP0` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | ScoreVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | VTS% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2 - W3_ArmC_TF2_s1` | Cond TrueVic% | 23 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 23 (0/0) | 1.0000 | - |

## 4. Per-Cohort Architecture Decomposition Summary (Headline `TrueVic%` / `VTS%` Deltas)

| Cohort | HookCal (`W3_ArmA_V3Cal-M13_base`) | Entity+MLP0 (`W3_ArmB_MLP0-W3_ArmA_V3Cal`) | TF2_s1 Attn (`W3_ArmC_TF2_s1-W3_ArmB_MLP0`) | TF2_s2 Attn (`W3_ArmD_TF2_s2-W3_ArmB_MLP0`) | Seed Repro (`W3_ArmD_TF2_s2-W3_ArmC_TF2_s1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | TV: -13.9% [-30.6, +2.8]<br>VTS: -5.6% [-27.8, +16.7] | TV: +0.0% [-13.9, +13.9]<br>VTS: +5.6% [-13.9, +25.0] | TV: +0.0% [-16.7, +13.9]<br>VTS: -13.9% [-36.1, +8.3] | TV: -2.8% [-16.7, +11.1]<br>VTS: -5.6% [-25.0, +13.9] | TV: -2.8% [-8.3, +0.0]<br>VTS: +8.3% [-8.3, +27.8] |
| `Ancient_Solo1v5_King100_T600` | TV: -5.6% [-13.9, +0.0]<br>VTS: -8.3% [-19.4, +0.0] | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [-8.3, +8.3] | TV: +2.8% [+0.0, +8.3]<br>VTS: +0.0% [-8.3, +8.3] | TV: +5.6% [+0.0, +13.9]<br>VTS: +5.6% [-5.6, +16.7] | TV: +2.8% [+0.0, +8.3]<br>VTS: +5.6% [+0.0, +13.9] |
| `Ancient_Solo1v5_Emp100_T600` | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] | TV: +5.6% [+0.0, +13.9]<br>VTS: +8.3% [+0.0, +19.4] | TV: -2.8% [-8.3, +0.0]<br>VTS: -5.6% [-13.9, +0.0] | TV: -5.6% [-13.9, +0.0]<br>VTS: -8.3% [-19.4, +0.0] | TV: -2.8% [-8.3, +0.0]<br>VTS: -2.8% [-8.3, +0.0] |
| `Ren_Solo1v5_King100_T300` | TV: -5.6% [-25.0, +13.9]<br>VTS: -5.6% [-25.0, +13.9] | TV: +2.8% [-19.4, +27.8]<br>VTS: +2.8% [-19.4, +27.8] | TV: -2.8% [-27.8, +19.4]<br>VTS: -2.8% [-27.8, +19.4] | TV: -25.0% [-44.4, -2.8]<br>VTS: -19.4% [-41.7, +2.8] | TV: -22.2% [-38.9, -5.6]<br>VTS: -16.7% [-33.3, +0.0] |
| `Ancient_Solo1v5_Deity100_T420` | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] | TV: +0.0% [+0.0, +0.0]<br>VTS: +0.0% [+0.0, +0.0] |

## 5. Survival, Capital-Fall & T100 Real-Empire Diagnostics (Highlighting Deity Probe)

| Cohort | Arm | SurvT150% | SurvT250% | AliveEnd% | CapFell% | Med CapFall | Med Elim | T100 Cities | T100 Wrk | T100 Prod | Wonders | Caps/Lost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `M13_base` | 100.0% | 100.0% | 97.2% | 5.6% | 370.0 | 405.0 | 2.5 | 1.2 | 22.3 | 18.8 | 1.6/0.5 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal` | 100.0% | 100.0% | 88.9% | 13.9% | 432.0 | 430.0 | 2.3 | 1.0 | 22.2 | 15.8 | 1.7/0.6 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0` | 100.0% | 100.0% | 91.7% | 8.3% | 373.0 | 416.0 | 2.3 | 1.1 | 21.8 | 18.0 | 3.2/0.4 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1` | 100.0% | 100.0% | 94.4% | 5.6% | 375.5 | 376.5 | 2.4 | 1.1 | 22.4 | 18.2 | 1.2/0.4 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2` | 100.0% | 97.2% | 91.7% | 8.3% | 373.0 | 373.0 | 2.5 | 1.0 | 21.5 | 16.6 | 1.9/0.4 |
| `Ancient_Solo1v5_King100_T600` | `M13_base` | 97.2% | 91.7% | 52.8% | 61.1% | 313.0 | 329.5 | 2.5 | 1.0 | 19.0 | 6.9 | 0.2/2.1 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal` | 94.4% | 77.8% | 38.9% | 72.2% | 283.0 | 298.0 | 2.4 | 0.7 | 16.7 | 4.1 | 0.1/2.7 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0` | 97.2% | 88.9% | 50.0% | 58.3% | 271.0 | 314.0 | 2.4 | 1.0 | 18.7 | 6.6 | 0.2/2.3 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1` | 100.0% | 91.7% | 47.2% | 61.1% | 311.5 | 330.0 | 2.7 | 0.9 | 19.8 | 6.0 | 0.2/2.4 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2` | 94.4% | 75.0% | 55.6% | 66.7% | 285.0 | 270.5 | 2.3 | 0.8 | 18.4 | 4.9 | 0.3/2.2 |
| `Ancient_Solo1v5_Emp100_T600` | `M13_base` | 94.4% | 75.0% | 38.9% | 77.8% | 277.0 | 289.5 | 2.6 | 1.1 | 21.8 | 2.5 | 0.2/2.8 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal` | 97.2% | 66.7% | 25.0% | 88.9% | 276.5 | 294.5 | 2.6 | 0.5 | 17.8 | 1.4 | 0.2/3.2 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0` | 86.1% | 75.0% | 38.9% | 75.0% | 272.0 | 275.5 | 2.6 | 0.8 | 20.9 | 4.3 | 0.2/2.7 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1` | 94.4% | 80.6% | 30.6% | 86.1% | 295.0 | 304.0 | 2.7 | 0.8 | 20.9 | 1.9 | 0.2/3.4 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2` | 94.4% | 66.7% | 27.8% | 80.6% | 240.0 | 264.0 | 2.4 | 0.7 | 18.9 | 2.4 | 0.2/2.8 |
| `Ren_Solo1v5_King100_T300` | `M13_base` | 97.2% | 80.6% | 80.6% | 22.2% | 159.0 | 173.0 | 4.8 | 3.4 | 69.5 | 7.1 | 0.1/1.6 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal` | 100.0% | 77.8% | 75.0% | 30.6% | 203.0 | 209.0 | 5.0 | 3.5 | 73.8 | 6.9 | 0.1/2.1 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0` | 97.2% | 75.0% | 75.0% | 30.6% | 162.0 | 169.0 | 4.8 | 3.7 | 67.9 | 7.0 | 0.0/1.9 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1` | 94.4% | 69.4% | 75.0% | 38.9% | 179.5 | 171.0 | 5.0 | 3.7 | 65.1 | 5.7 | 0.2/2.2 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2` | 97.2% | 80.6% | 80.6% | 44.4% | 211.5 | 215.0 | 5.1 | 3.6 | 70.7 | 5.1 | 0.2/2.8 |
| `Ancient_Solo1v5_Deity100_T420` | `M13_base` | 52.2% | 17.4% | 17.4% | 91.3% | 111.0 | 132.0 | 1.7 | 0.8 | 14.1 | 0.4 | 0.1/2.3 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal` | 54.2% | 12.5% | 8.3% | 95.8% | 144.0 | 152.0 | 1.5 | 0.5 | 9.5 | 0.1 | 0.2/2.4 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0` | 62.5% | 25.0% | 20.8% | 100.0% | 117.5 | 160.0 | 1.4 | 0.5 | 11.2 | 0.1 | 0.3/2.4 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1` | 41.7% | 12.5% | 33.3% | 91.7% | 106.0 | 112.0 | 1.5 | 0.5 | 10.9 | 0.6 | 0.3/2.1 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2` | 52.2% | 21.7% | 21.7% | 100.0% | 100.0 | 161.0 | 1.2 | 0.4 | 9.1 | 0.0 | 0.4/2.5 |

## 6. Loaded 6-Brain Verification (`CVN3`/`CVN4` Header & `CIV5_W12_HOOK_CAL` Audit)

| Arm | `CIV5_W12_HOOK_CAL` | Major (`magic`, `d_e`, `n_ent_layers`, `ent_flags`) | Tactical (`d_strat`) | Diplo (`d_strat`) | Civics | CS | Barb |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `M13_base` | `0` | 4179KB CVN3 (hooks=7) | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W3_ArmA_V3Cal` | `1` | 4179KB CVN3 (hooks=7) | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W3_ArmB_MLP0` | `1` | 5217KB CVN4 (d_e=128, n_ent_layers=0, ent_flags=0x0) | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W3_ArmC_TF2_s1` | `1` | 6248KB CVN4 (d_e=128, n_ent_layers=2, ent_flags=0x3) | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
| `W3_ArmD_TF2_s2` | `1` | 6248KB CVN4 (d_e=128, n_ent_layers=2, ent_flags=0x3) | 99KB (d=0) | 80KB (d=0) | 58KB | 56KB | 35KB |
