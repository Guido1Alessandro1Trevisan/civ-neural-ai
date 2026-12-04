# Exp1 3-Way Matched Post-Pilot Certified Evaluation Report

- **Arms:** `M10_frozen` (M10 baseline) vs `ArmA_VTS` (Arm A) vs `ArmB_VIC` (Arm B)
- **Generated:** 2026-12-04T20:31:32Z
- **Accounting:** **PASS (100% scheduled == counted)** — `540/540` games across `8/8` shards (WARNING: 1 missing/crashed games)
- **Terminal Breakdown:** `engine_victory=384` | `time_victory=113` | `external_cutoff=42` | `missing=1`
- **Stats:** 5000 map-seed clustered bootstrap reps (alpha=0.05), exact two-sided McNemar test on matched `(map, seed, seat)` pairs. **Strictly separated blocks — Ancient and Later-Era are NEVER pooled.**

## 1. 100% Accounting, Median End Turn & Victory Breakdown (Per Block x Arm)

| Block | Era | Turns | Arm | Sched | Counted | EngVic | TimeVic | ExtCut | Missing | Med EndTurn | Victory Breakdown | Check |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `M10_frozen` | 36 | 36 | 6 | 29 | 0 | 1 | 500.0 | Diplomatic:1, Missing:1, Space Race:5, Time:29 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `ArmA_VTS` | 36 | 36 | 14 | 22 | 0 | 0 | 500.0 | Diplomatic:4, Space Race:10, Time:22 | OK |
| `Ancient_Solo1v5_Fair_T600` | `ERA_ANCIENT` | 600 | `ArmB_VIC` | 36 | 36 | 6 | 30 | 0 | 0 | 500.0 | Space Race:6, Time:30 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `M10_frozen` | 36 | 36 | 24 | 12 | 0 | 0 | 471.0 | Cultural:1, Diplomatic:12, Space Race:11, Time:12 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `ArmA_VTS` | 36 | 36 | 31 | 5 | 0 | 0 | 464.0 | Cultural:1, Diplomatic:15, Space Race:15, Time:5 | OK |
| `Ancient_Solo1v5_King100_T600` | `ERA_ANCIENT` | 600 | `ArmB_VIC` | 36 | 36 | 27 | 9 | 0 | 0 | 476.5 | Cultural:2, Diplomatic:9, Space Race:16, Time:9 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `M10_frozen` | 36 | 36 | 35 | 1 | 0 | 0 | 436.5 | Cultural:2, Diplomatic:16, Domination:1, Space Race:16, Time:1 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `ArmA_VTS` | 36 | 36 | 32 | 4 | 0 | 0 | 451.5 | Diplomatic:9, Domination:1, Space Race:22, Time:4 | OK |
| `Ancient_Solo1v5_Emp100_T600` | `ERA_ANCIENT` | 600 | `ArmB_VIC` | 36 | 36 | 35 | 1 | 0 | 0 | 435.5 | Diplomatic:12, Domination:4, Space Race:19, Time:1 | OK |
| `Ren_Solo1v5_Fair_T300` | `ERA_RENAISSANCE` | 300 | `M10_frozen` | 36 | 36 | 26 | 0 | 10 | 0 | 272.5 | Diplomatic:5, ExternalCutoff:10, Space Race:21 | OK |
| `Ren_Solo1v5_Fair_T300` | `ERA_RENAISSANCE` | 300 | `ArmA_VTS` | 36 | 36 | 25 | 0 | 11 | 0 | 274.5 | Diplomatic:4, ExternalCutoff:11, Space Race:21 | OK |
| `Ren_Solo1v5_Fair_T300` | `ERA_RENAISSANCE` | 300 | `ArmB_VIC` | 36 | 36 | 25 | 0 | 11 | 0 | 261.0 | Diplomatic:4, ExternalCutoff:11, Space Race:21 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `M10_frozen` | 36 | 36 | 33 | 0 | 3 | 0 | 268.0 | Diplomatic:9, Domination:1, ExternalCutoff:3, Space Race:23 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `ArmA_VTS` | 36 | 36 | 33 | 0 | 3 | 0 | 268.0 | Diplomatic:10, Domination:1, ExternalCutoff:3, Space Race:22 | OK |
| `Ren_Solo1v5_King100_T300` | `ERA_RENAISSANCE` | 300 | `ArmB_VIC` | 36 | 36 | 32 | 0 | 4 | 0 | 269.5 | Diplomatic:9, Domination:1, ExternalCutoff:4, Space Race:22 | OK |
| **TOTAL** | ALL (unpooled) | - | ALL 3 ARMS | **540** | **540** | **384** | **113** | **42** | **1** | - | - | **OK** |

## 2. Per-Arm Win Rates (Map-Seed Clustered 95% CIs, Strictly Per Named Block)

| Block | Tier | Metric | n_seeds | M10_frozen [95% CI] | ArmA_VTS [95% CI] | ArmB_VIC [95% CI] |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | TrueVic% | 35 | 14.3% [2.9, 25.7] | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Cond TrueVic% | 6/14/6 | 83.3% [50.0, 100.0] (5/6) | 71.4% [50.0, 92.9] (10/14) | 100.0% [100.0, 100.0] (6/6) |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | VTS% | 35 | 68.6% [54.3, 82.9] | 69.4% [52.8, 83.3] | 63.9% [47.2, 77.8] |
| `Ancient_Solo1v5_Fair_T600` | PRIMARY | Score% | 35 | 68.6% [54.3, 82.9] | 77.8% [63.9, 88.9] | 72.2% [58.3, 86.1] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | TrueVic% | 36 | 2.8% [0.0, 8.3] | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Cond TrueVic% | 24/31/27 | 4.2% [0.0, 12.5] (1/24) | 12.9% [3.2, 25.8] (4/31) | 7.4% [0.0, 18.5] (2/27) |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | VTS% | 36 | 5.6% [0.0, 13.9] | 16.7% [5.6, 30.6] | 8.3% [0.0, 19.4] |
| `Ancient_Solo1v5_King100_T600` | SECONDARY | Score% | 36 | 11.1% [2.8, 22.2] | 19.4% [8.3, 33.3] | 11.1% [2.8, 22.2] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | TrueVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Cond TrueVic% | 35/32/35 | 2.9% [0.0, 8.6] (1/35) | 0.0% [0.0, 0.0] (0/32) | 0.0% [0.0, 0.0] (0/35) |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] |
| `Ancient_Solo1v5_Emp100_T600` | SECONDARY | Score% | 36 | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] |
| `Ren_Solo1v5_Fair_T300` | LATER_ERA | TrueVic% | 36 | 63.9% [47.2, 80.6] | 58.3% [41.7, 75.0] | 61.1% [44.4, 77.8] |
| `Ren_Solo1v5_Fair_T300` | LATER_ERA | Cond TrueVic% | 26/25/25 | 88.5% [73.1, 100.0] (23/26) | 84.0% [68.0, 96.0] (21/25) | 88.0% [72.0, 100.0] (22/25) |
| `Ren_Solo1v5_Fair_T300` | LATER_ERA | VTS% | 36 | 75.0% [61.1, 88.9] | 75.0% [61.1, 88.9] | 83.3% [69.4, 94.4] |
| `Ren_Solo1v5_Fair_T300` | LATER_ERA | Score% | 36 | 83.3% [69.4, 94.4] | 80.6% [66.7, 91.7] | 86.1% [75.0, 97.2] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | TrueVic% | 36 | 8.3% [0.0, 19.4] | 25.0% [11.1, 38.9] | 16.7% [5.6, 30.6] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Cond TrueVic% | 33/33/32 | 9.1% [0.0, 21.2] (3/33) | 27.3% [12.1, 42.4] (9/33) | 18.8% [6.2, 34.4] (6/32) |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | VTS% | 36 | 8.3% [0.0, 19.4] | 25.0% [11.1, 38.9] | 16.7% [5.6, 30.6] |
| `Ren_Solo1v5_King100_T300` | LATER_ERA | Score% | 36 | 16.7% [5.6, 30.6] | 25.0% [11.1, 38.9] | 25.0% [11.1, 38.9] |

## 3. Pairwise Comparisons (Map-Seed Clustered 95% CIs & Exact McNemar — Every Named Block Separately)

| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Ancient_Solo1v5_Fair_T600` | `ArmA_VTS - M10_frozen` | TrueVic% | 35 | 14.3% [2.9, 25.7] | 27.8% [13.9, 41.7] | +11.4% [+0.0, +25.7] | 35 (5/1) | 0.2188 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmA_VTS - M10_frozen` | Cond TrueVic% | 5 | 83.3% [50.0, 100.0] | 71.4% [50.0, 92.9] | +20.0% [+0.0, +60.0] | 5 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmA_VTS - M10_frozen` | VTS% | 35 | 68.6% [54.3, 82.9] | 69.4% [52.8, 83.3] | +0.0% [-20.0, +20.0] | 35 (7/7) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmA_VTS - M10_frozen` | Score% | 35 | 68.6% [54.3, 82.9] | 77.8% [63.9, 88.9] | +8.6% [-8.6, +25.7] | 35 (7/4) | 0.5488 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - M10_frozen` | TrueVic% | 35 | 14.3% [2.9, 25.7] | 16.7% [5.6, 30.6] | +2.9% [-8.6, +14.3] | 35 (3/2) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - M10_frozen` | Cond TrueVic% | 4 | 83.3% [50.0, 100.0] | 100.0% [100.0, 100.0] | +25.0% [+0.0, +75.0] | 4 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - M10_frozen` | VTS% | 35 | 68.6% [54.3, 82.9] | 63.9% [47.2, 77.8] | -5.7% [-28.6, +17.1] | 35 (8/10) | 0.8145 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - M10_frozen` | Score% | 35 | 68.6% [54.3, 82.9] | 72.2% [58.3, 86.1] | +2.9% [-17.1, +22.9] | 35 (7/6) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - ArmA_VTS` | TrueVic% | 36 | 27.8% [13.9, 41.7] | 16.7% [5.6, 30.6] | -11.1% [-25.0, +0.0] | 36 (1/5) | 0.2188 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - ArmA_VTS` | Cond TrueVic% | 5 | 71.4% [50.0, 92.9] | 100.0% [100.0, 100.0] | +0.0% [+0.0, +0.0] | 5 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - ArmA_VTS` | VTS% | 36 | 69.4% [52.8, 83.3] | 63.9% [47.2, 77.8] | -5.6% [-22.2, +11.1] | 36 (4/6) | 0.7539 | - |
| `Ancient_Solo1v5_Fair_T600` | `ArmB_VIC - ArmA_VTS` | Score% | 36 | 77.8% [63.9, 88.9] | 72.2% [58.3, 86.1] | -5.6% [-22.2, +8.4] | 36 (3/5) | 0.7266 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmA_VTS - M10_frozen` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 11.1% [2.8, 22.2] | +8.3% [-2.8, +22.2] | 36 (4/1) | 0.3750 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmA_VTS - M10_frozen` | Cond TrueVic% | 22 | 4.2% [0.0, 12.5] | 12.9% [3.2, 25.8] | +13.6% [-4.5, +31.8] | 22 (4/1) | 0.3750 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmA_VTS - M10_frozen` | VTS% | 36 | 5.6% [0.0, 13.9] | 16.7% [5.6, 30.6] | +11.1% [-2.8, +27.8] | 36 (6/2) | 0.2891 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmA_VTS - M10_frozen` | Score% | 36 | 11.1% [2.8, 22.2] | 19.4% [8.3, 33.3] | +8.3% [-2.8, +19.4] | 36 (4/1) | 0.3750 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - M10_frozen` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 5.6% [0.0, 13.9] | +2.8% [+0.0, +8.3] | 36 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - M10_frozen` | Cond TrueVic% | 19 | 4.2% [0.0, 12.5] | 7.4% [0.0, 18.5] | +5.3% [+0.0, +15.8] | 19 (1/0) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - M10_frozen` | VTS% | 36 | 5.6% [0.0, 13.9] | 8.3% [0.0, 19.4] | +2.8% [-5.6, +13.9] | 36 (2/1) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - M10_frozen` | Score% | 36 | 11.1% [2.8, 22.2] | 11.1% [2.8, 22.2] | +0.0% [-11.1, +11.1] | 36 (2/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - ArmA_VTS` | TrueVic% | 36 | 11.1% [2.8, 22.2] | 5.6% [0.0, 13.9] | -5.6% [-16.7, +5.6] | 36 (1/3) | 0.6250 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - ArmA_VTS` | Cond TrueVic% | 25 | 12.9% [3.2, 25.8] | 7.4% [0.0, 18.5] | -4.0% [-16.0, +8.0] | 25 (1/2) | 1.0000 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - ArmA_VTS` | VTS% | 36 | 16.7% [5.6, 30.6] | 8.3% [0.0, 19.4] | -8.3% [-22.2, +2.8] | 36 (1/4) | 0.3750 | - |
| `Ancient_Solo1v5_King100_T600` | `ArmB_VIC - ArmA_VTS` | Score% | 36 | 19.4% [8.3, 33.3] | 11.1% [2.8, 22.2] | -8.3% [-19.4, +2.8] | 36 (1/4) | 0.3750 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmA_VTS - M10_frozen` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmA_VTS - M10_frozen` | Cond TrueVic% | 32 | 2.9% [0.0, 8.6] | 0.0% [0.0, 0.0] | -3.1% [-9.4, +0.0] | 32 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmA_VTS - M10_frozen` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [-8.3, +8.3] | 36 (1/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmA_VTS - M10_frozen` | Score% | 36 | 5.6% [0.0, 13.9] | 2.8% [0.0, 8.3] | -2.8% [-11.1, +5.6] | 36 (1/2) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - M10_frozen` | TrueVic% | 36 | 2.8% [0.0, 8.3] | 0.0% [0.0, 0.0] | -2.8% [-8.3, +0.0] | 36 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - M10_frozen` | Cond TrueVic% | 35 | 2.9% [0.0, 8.6] | 0.0% [0.0, 0.0] | -2.9% [-8.6, +0.0] | 35 (0/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - M10_frozen` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [-8.3, +8.3] | 36 (1/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - M10_frozen` | Score% | 36 | 5.6% [0.0, 13.9] | 8.3% [0.0, 19.4] | +2.8% [-5.6, +11.1] | 36 (2/1) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - ArmA_VTS` | TrueVic% | 36 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - ArmA_VTS` | Cond TrueVic% | 32 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0% [+0.0, +0.0] | 32 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - ArmA_VTS` | VTS% | 36 | 2.8% [0.0, 8.3] | 2.8% [0.0, 8.3] | +0.0% [+0.0, +0.0] | 36 (0/0) | 1.0000 | - |
| `Ancient_Solo1v5_Emp100_T600` | `ArmB_VIC - ArmA_VTS` | Score% | 36 | 2.8% [0.0, 8.3] | 8.3% [0.0, 19.4] | +5.6% [+0.0, +13.9] | 36 (2/0) | 0.5000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmA_VTS - M10_frozen` | TrueVic% | 36 | 63.9% [47.2, 80.6] | 58.3% [41.7, 75.0] | -5.6% [-27.8, +16.7] | 36 (8/10) | 0.8145 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmA_VTS - M10_frozen` | Cond TrueVic% | 18 | 88.5% [73.1, 100.0] | 84.0% [68.0, 96.0] | -11.1% [-33.3, +11.1] | 18 (1/3) | 0.6250 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmA_VTS - M10_frozen` | VTS% | 36 | 75.0% [61.1, 88.9] | 75.0% [61.1, 88.9] | +0.0% [-13.9, +13.9] | 36 (4/4) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmA_VTS - M10_frozen` | Score% | 36 | 83.3% [69.4, 94.4] | 80.6% [66.7, 91.7] | -2.8% [-16.7, +11.1] | 36 (3/4) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - M10_frozen` | TrueVic% | 36 | 63.9% [47.2, 80.6] | 61.1% [44.4, 77.8] | -2.8% [-25.0, +16.7] | 36 (7/8) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - M10_frozen` | Cond TrueVic% | 18 | 88.5% [73.1, 100.0] | 88.0% [72.0, 100.0] | +0.0% [-16.7, +16.7] | 18 (1/1) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - M10_frozen` | VTS% | 36 | 75.0% [61.1, 88.9] | 83.3% [69.4, 94.4] | +8.3% [-2.8, +19.4] | 36 (4/1) | 0.3750 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - M10_frozen` | Score% | 36 | 83.3% [69.4, 94.4] | 86.1% [75.0, 97.2] | +2.8% [-8.3, +13.9] | 36 (3/2) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - ArmA_VTS` | TrueVic% | 36 | 58.3% [41.7, 75.0] | 61.1% [44.4, 77.8] | +2.8% [-16.7, +19.4] | 36 (6/5) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - ArmA_VTS` | Cond TrueVic% | 21 | 84.0% [68.0, 96.0] | 88.0% [72.0, 100.0] | +4.8% [-14.3, +23.8] | 21 (3/2) | 1.0000 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - ArmA_VTS` | VTS% | 36 | 75.0% [61.1, 88.9] | 83.3% [69.4, 94.4] | +8.3% [-5.6, +22.2] | 36 (5/2) | 0.4531 | - |
| `Ren_Solo1v5_Fair_T300` | `ArmB_VIC - ArmA_VTS` | Score% | 36 | 80.6% [66.7, 91.7] | 86.1% [75.0, 97.2] | +5.6% [-5.6, +16.7] | 36 (3/1) | 0.6250 | - |
| `Ren_Solo1v5_King100_T300` | `ArmA_VTS - M10_frozen` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 25.0% [11.1, 38.9] | +16.7% [+0.0, +33.3] | 36 (8/2) | 0.1094 | - |
| `Ren_Solo1v5_King100_T300` | `ArmA_VTS - M10_frozen` | Cond TrueVic% | 31 | 9.1% [0.0, 21.2] | 27.3% [12.1, 42.4] | +22.6% [+6.5, +38.7] | 31 (8/1) | 0.0391 | CI*+p* |
| `Ren_Solo1v5_King100_T300` | `ArmA_VTS - M10_frozen` | VTS% | 36 | 8.3% [0.0, 19.4] | 25.0% [11.1, 38.9] | +16.7% [+0.0, +33.3] | 36 (8/2) | 0.1094 | - |
| `Ren_Solo1v5_King100_T300` | `ArmA_VTS - M10_frozen` | Score% | 36 | 16.7% [5.6, 30.6] | 25.0% [11.1, 38.9] | +8.3% [-8.3, +25.0] | 36 (7/4) | 0.5488 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - M10_frozen` | TrueVic% | 36 | 8.3% [0.0, 19.4] | 16.7% [5.6, 30.6] | +8.3% [-8.3, +25.0] | 36 (6/3) | 0.5078 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - M10_frozen` | Cond TrueVic% | 29 | 9.1% [0.0, 21.2] | 18.8% [6.2, 34.4] | +10.3% [-10.3, +31.0] | 29 (6/3) | 0.5078 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - M10_frozen` | VTS% | 36 | 8.3% [0.0, 19.4] | 16.7% [5.6, 30.6] | +8.3% [-8.3, +25.0] | 36 (6/3) | 0.5078 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - M10_frozen` | Score% | 36 | 16.7% [5.6, 30.6] | 25.0% [11.1, 38.9] | +8.3% [-11.1, +25.0] | 36 (7/4) | 0.5488 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - ArmA_VTS` | TrueVic% | 36 | 25.0% [11.1, 38.9] | 16.7% [5.6, 30.6] | -8.3% [-19.4, +2.8] | 36 (1/4) | 0.3750 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - ArmA_VTS` | Cond TrueVic% | 29 | 27.3% [12.1, 42.4] | 18.8% [6.2, 34.4] | -10.3% [-24.1, +3.4] | 29 (1/4) | 0.3750 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - ArmA_VTS` | VTS% | 36 | 25.0% [11.1, 38.9] | 16.7% [5.6, 30.6] | -8.3% [-19.4, +2.8] | 36 (1/4) | 0.3750 | - |
| `Ren_Solo1v5_King100_T300` | `ArmB_VIC - ArmA_VTS` | Score% | 36 | 25.0% [11.1, 38.9] | 25.0% [11.1, 38.9] | +0.0% [-13.9, +13.9] | 36 (3/3) | 1.0000 | - |
