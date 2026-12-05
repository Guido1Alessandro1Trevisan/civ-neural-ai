# Civ 5 Post-Game Gameplay Forensics & Strategic Failure Report

- **Inputs:** `experiments/wave3_fiveway_t600_records.jsonl` | **Runtime:** `0.013s`
- **Games Analyzed:** `838` (`csv=0`, `jsonl=838`, `jsonl+csv_enriched=0`, `missing_skipped=2`)
- **Outcomes:** `TrueVic=12.2%` (102/838) | `ScoreVic=22.0%` (184/838) | `Losses=654` | `CapFell=53.7%` (Med CapFall `223.5`)

## D. Automated Top-5 Failure-Mode Ranking (Across Lost Games)

1. **Zero Conquest / Expansion — `83.3%` of losses** (`545/654`)
   - *Fix focus:* NN captured 0 enemy cities all game (check H4 war targeting, siege production, tactical push)
   - *Example:* `...Emp100_T600__s992007_pangaea__seat0__C_W3_ArmC_TF2_s1: 0 caps / 3 lost by T500, T100c=3/5.4`
   - *Example:* `...p100_T600__s992107_continents__seat0__A_W3_ArmA_V3Cal: 0 caps / 3 lost by T500, T100c=3/4.4`
2. **Unimproved Tiles / Worker Deficit — `80.6%` of losses** (`527/654`)
   - *Fix focus:* Low worker count (<=1 at T100 or <0.5/city) or unimproved tiles (Imp/Pop <0.55); raise Econ/H0 worker priority
   - *Example:* `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 wrk=0 vs 5.8`
   - *Example:* `...Deity100_T420__s994002_pangaea__seat1__B_W3_ArmB_MLP0: T100 wrk=0 vs 6.2`
3. **Capital Fall / Military Collapse — `68.7%` of losses** (`449/654`)
   - *Fix focus:* Original capital captured (early rush <T120, mid T120..220, or late >T220); check defense/military parity
   - *Example:* `...100_T300__s993109_continents__seat2__C_W3_ArmC_TF2_s1: cap fell T52 [Early Rush (<T120)], elim T77, lost=3`
   - *Example:* `...100_T420__s994108_continents__seat3__C_W3_ArmC_TF2_s1: cap fell T54 [Early Rush (<T120)], elim T54, lost=1`
4. **Early Under-Expansion (T100 Cities Deficit) — `52.3%` of losses** (`342/654`)
   - *Fix focus:* <=2 cities at T100 or <0.55x opponent city count; raise H0 Settler cadence & expansion chain
   - *Example:* `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 cities=0 vs 5.8 opp (0.00x)`
   - *Example:* `...Deity100_T420__s994002_pangaea__seat1__B_W3_ArmB_MLP0: T100 cities=0 vs 6.0 opp (0.00x)`
5. **Early Production Deficit (T100 Prod <0.5x Opp) — `50.6%` of losses** (`331/654`)
   - *Fix focus:* Pop stalled >=20% of T>=80 turns despite >=+5 hap, or severe production gap (<0.65x winner / <0.5x T100 opp)
   - *Example:* `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 prod 0 vs 67.6 opp (0.00x), end T349`
   - *Example:* `...Deity100_T420__s994002_pangaea__seat1__B_W3_ArmB_MLP0: T100 prod 0 vs 74.6 opp (0.00x), end T309`

| Rank | Failure Mode | % of Losses | Count | Top Concrete Example |
| ---: | :--- | ---: | ---: | :--- |
| 1 | Zero Conquest / Expansion | 83.3% | 545/654 | `...Emp100_T600__s992007_pangaea__seat0__C_W3_ArmC_TF2_s1: 0 caps / 3 lost by T500, T100c=3/5.4` |
| 2 | Unimproved Tiles / Worker Deficit | 80.6% | 527/654 | `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 wrk=0 vs 5.8` |
| 3 | Capital Fall / Military Collapse | 68.7% | 449/654 | `...100_T300__s993109_continents__seat2__C_W3_ArmC_TF2_s1: cap fell T52 [Early Rush (<T120)], elim T77, lost=3` |
| 4 | Early Under-Expansion (T100 Cities Deficit) | 52.3% | 342/654 | `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 cities=0 vs 5.8 opp (0.00x)` |
| 5 | Early Production Deficit (T100 Prod <0.5x Opp) | 50.6% | 331/654 | `...eity100_T420__s994002_pangaea__seat1__A_W3_ArmA_V3Cal: T100 prod 0 vs 67.6 opp (0.00x), end T349` |
| 6 | Survived Yet Lost Space/Diplo Race | 19.9% | 130/654 | `...ng100_T600__s991102_continents__seat1__B_W3_ArmB_MLP0: survived to T489, lost Diplo, wonders=27, caps=6` |
| 7 | Wonder Hoarding (Wonder-Trap) | 17.9% | 117/654 | `...v5_Fair_T600__s990102_continents__seat1__M13_M13_base: 28 wonders, lost Diplo T483` |
| 8 | Score/VTS-Lead Engine Choke (JSONL Proxy) | 6.1% | 40/654 | `...v5_Fair_T600__s990102_continents__seat1__M13_M13_base: Score #1 yet lost Diplo T483` |

### Per-Cohort Top-3 Failure Modes (Unpooled)

| Cohort | Losses / N | #1 Failure Mode | #2 Failure Mode | #3 Failure Mode |
| :--- | ---: | :--- | :--- | :--- |
| `Ancient_Solo1v5_Deity100_T420` | 118/118 | Unimproved Tiles / Worker Deficit (98%) | Capital Fall / Military Collapse (96%) | Early Production Deficit (T100 Prod <0.5x Opp) (93%) |
| `Ancient_Solo1v5_Emp100_T600` | 176/180 | Unimproved Tiles / Worker Deficit (94%) | Zero Conquest / Expansion (87%) | Capital Fall / Military Collapse (84%) |
| `Ancient_Solo1v5_Fair_T600` | 81/180 | Unimproved Tiles / Worker Deficit (89%) | Early Under-Expansion (T100 Cities Deficit) (68%) | Wonder Hoarding (Wonder-Trap) (68%) |
| `Ancient_Solo1v5_King100_T600` | 169/180 | Unimproved Tiles / Worker Deficit (95%) | Zero Conquest / Expansion (86%) | Capital Fall / Military Collapse (68%) |
| `Ren_Solo1v5_King100_T300` | 110/180 | Zero Conquest / Expansion (91%) | Capital Fall / Military Collapse (54%) | Survived Yet Lost Space/Diplo Race (41%) |

## A. Growth & Economy Stall Autopsy

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **PopStallTurns%** (`T>=80`, 10t dPop<=0 & hap>=+5) | `-` | pooled `0/0` turns (mean/game `-`) |
| **WastedHappinessMean** (`max(0, hap-10)` on `T>=80`) | `-` | excess happiness above +10 |
| **ImprovedPerPop** (`improved_plots / max(1, pop)`) | `-` | mid/late mean (`T>=80`) |
| **WorkersPerCity** | `0.47` | T100 `WorkersPerCity=0.47` |
| **ProdGapToWinner** (NN / Winner) | `T150:-x / T200:-x / End:-x` | Losses only: `T150:-x / T200:-x / End:-x` |

## B. Closing & Wonder-Trap Autopsy

| Metric | Value | Detail |
| :--- | ---: | :--- |
| **LateWondersBuilt** (`T>110`, CSV) | `-` | Total NN Wonders mean `6.9` |
| **WonderHoardRate%** (`wonders>=12` losing Space Race) | `7.0%` | `20/286` Space losses (`117/654` = `17.9%` of all losses) |
| **TechLeadChokeRate%** (`#1` Tech/Score yet lost EngineVic) | `4.8%` of games | `40/234` led games (`17.1%`) [jsonl_score_vts_proxy] |
| **Median Victory Turn (NN Wins vs AI Wins)** | `NN: 250.0 vs AI: 411.0` | All EngineVic med `396.0` |
| **WinnerVictoryBreakdown (All)** | `Sp:382 Dip:188 Dom:32 Cul:15 Tim:205 Cut:16` | NN Wins: `Sp:96 Dip:6 Tim:82` | AI Wins: `Sp:286 Dip:182 Dom:32 Cul:15 Tim:123 Cut:16` |

## C. War, Expansion & Survival Autopsy

| Metric | Value | Detail |
| :--- | ---: | :--- |
| **EarlySuicideWarRate%** (NN DoW `T<=90` `<0.5x` mil) | `-` of games | `0/0` early NN DoWs (`-`) |
| **IdleArmyRate%** (`mil_units>=40` & `0` caps all game) | `-` of alive turns | `0/0` turns; `0/0` CSV games (`-`) |
| **DeadlockedWarRate%** (`>=40t` war, `0` caps either side) | `-` of NN wars | `0/0` wars; `0/0` games (med dur `-t`) |
| **CapFallCause (All Games)** | `Early:8.5% / Mid:17.9% / Late:27.3% / Surv:46.3%` | counts `E:71 M:150 L:229 S:388` |
| **CapFallCause (Losses Only)** | `Early:10.9% / Mid:22.9% / Late:34.9% / Surv:31.3%` | Med CapFall `223.5` / Med Elim `242.0` |

## E. Per-Cohort x Per-Arm Forensic Breakdown (Unpooled)

| Cohort | Arm | N | TrueVic% | ScoreVic% | Med VicT (NN/AI) | T100 Cit (NN/Opp) | T100 Wrk (NN/Opp) | T100 Prod (NN/Opp) | Wonders (NN/Opp) | Caps/Lost | Med CapFall (Fall%) | CapFall (E/M/L/S) | Loss Vic Mix |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Ancient_Solo1v5_Deity100_T420` | `M13_base` | 23 | 0.0% | 0.0% | -/339.0 | 1.7/5.3 | 0.8/5.0 | 14.1/63.5 | 0.4/6.8 | 0.1/2.3 | 111.0 (91%) | 12/5/4/2 | Sp:19 Dip:2 Cul:2 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmA_V3Cal` | 24 | 0.0% | 0.0% | -/339.5 | 1.5/5.3 | 0.5/5.1 | 9.5/62.5 | 0.1/6.9 | 0.2/2.4 | 144.0 (96%) | 9/9/5/1 | Sp:20 Dip:1 Dom:2 Cul:1 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmB_MLP0` | 24 | 0.0% | 0.0% | -/333.0 | 1.4/5.4 | 0.5/5.1 | 11.2/64.0 | 0.1/6.8 | 0.3/2.4 | 117.5 (100%) | 12/7/5/0 | Sp:15 Dip:3 Dom:6 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmC_TF2_s1` | 24 | 0.0% | 0.0% | -/336.5 | 1.5/5.4 | 0.5/5.3 | 10.9/63.3 | 0.6/7.0 | 0.3/2.1 | 106.0 (92%) | 13/8/1/2 | Sp:18 Dip:4 Dom:1 Cul:1 |
| `Ancient_Solo1v5_Deity100_T420` | `W3_ArmD_TF2_s2` | 23 | 0.0% | 0.0% | -/334.0 | 1.2/5.4 | 0.4/5.2 | 9.1/65.0 | 0.0/7.1 | 0.4/2.5 | 100.0 (100%) | 13/6/4/0 | Sp:15 Dip:4 Dom:2 Cul:2 |
| `Ancient_Solo1v5_Emp100_T600` | `M13_base` | 36 | 0.0% | 0.0% | -/435.0 | 2.6/4.7 | 1.1/4.3 | 21.8/42.4 | 2.5/5.6 | 0.2/2.8 | 277.0 (78%) | 1/9/18/8 | Sp:17 Dip:15 Dom:3 Cul:1 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmA_V3Cal` | 36 | 0.0% | 0.0% | -/444.0 | 2.6/4.6 | 0.5/4.3 | 17.8/42.3 | 1.4/5.6 | 0.2/3.2 | 276.5 (89%) | 1/11/20/4 | Sp:18 Dip:10 Dom:4 Cul:3 Tim:1 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmB_MLP0` | 36 | 5.6% | 8.3% | 444.0/451.0 | 2.6/4.7 | 0.8/4.4 | 20.9/42.7 | 4.3/5.5 | 0.2/2.7 | 272.0 (75%) | 1/9/17/9 | Sp:22 Dip:9 Dom:2 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmC_TF2_s1` | 36 | 2.8% | 2.8% | 478.0/431.0 | 2.7/4.8 | 0.8/4.4 | 20.9/42.9 | 1.9/5.6 | 0.2/3.4 | 295.0 (86%) | 2/9/20/5 | Sp:18 Dip:8 Dom:3 Cul:3 Tim:3 |
| `Ancient_Solo1v5_Emp100_T600` | `W3_ArmD_TF2_s2` | 36 | 0.0% | 0.0% | -/438.0 | 2.4/4.7 | 0.7/4.4 | 18.9/42.2 | 2.4/5.6 | 0.2/2.8 | 240.0 (81%) | 1/10/18/7 | Sp:20 Dip:10 Dom:4 Tim:2 |
| `Ancient_Solo1v5_Fair_T600` | `M13_base` | 36 | 25.0% | 50.0% | 490.0/476.0 | 2.5/3.6 | 1.2/3.0 | 22.3/28.3 | 18.8/3.1 | 1.6/0.5 | 370.0 (6%) | 0/0/2/34 | Dip:5 Tim:13 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmA_V3Cal` | 36 | 11.1% | 58.3% | 492.0/- | 2.3/3.5 | 1.0/2.9 | 22.2/28.9 | 15.8/3.4 | 1.7/0.6 | 432.0 (14%) | 0/0/5/31 | Tim:15 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmB_MLP0` | 36 | 11.1% | 61.1% | 483.0/464.0 | 2.3/3.6 | 1.1/3.1 | 21.8/27.9 | 18.0/3.1 | 3.2/0.4 | 373.0 (8%) | 0/0/3/33 | Dip:3 Tim:11 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmC_TF2_s1` | 36 | 11.1% | 47.2% | 489.5/482.0 | 2.4/3.6 | 1.1/3.0 | 22.4/28.9 | 18.2/3.0 | 1.2/0.4 | 375.5 (6%) | 0/0/2/34 | Dip:6 Tim:13 |
| `Ancient_Solo1v5_Fair_T600` | `W3_ArmD_TF2_s2` | 36 | 8.3% | 58.3% | 490.0/493.5 | 2.5/3.6 | 1.0/3.0 | 21.5/28.7 | 16.6/3.2 | 1.9/0.4 | 373.0 (8%) | 0/0/3/33 | Dip:2 Tim:13 |
| `Ancient_Solo1v5_King100_T600` | `M13_base` | 36 | 5.6% | 8.3% | 471.0/466.5 | 2.5/4.3 | 1.0/4.0 | 19.0/37.4 | 6.9/5.0 | 0.2/2.1 | 313.0 (61%) | 0/4/18/14 | Sp:10 Dip:9 Cul:1 Tim:13 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmA_V3Cal` | 36 | 0.0% | 2.8% | -/464.0 | 2.4/4.3 | 0.7/3.9 | 16.7/37.2 | 4.1/5.1 | 0.1/2.7 | 283.0 (72%) | 0/8/18/10 | Sp:10 Dip:12 Dom:2 Tim:11 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmB_MLP0` | 36 | 0.0% | 5.6% | -/465.5 | 2.4/4.2 | 1.0/3.9 | 18.7/36.4 | 6.6/4.8 | 0.2/2.3 | 271.0 (58%) | 0/6/15/15 | Sp:9 Dip:15 Tim:10 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmC_TF2_s1` | 36 | 2.8% | 5.6% | 471.0/465.0 | 2.7/4.4 | 0.9/4.0 | 19.8/37.3 | 6.0/4.9 | 0.2/2.4 | 311.5 (61%) | 0/4/18/14 | Sp:10 Dip:9 Dom:1 Cul:1 Tim:13 |
| `Ancient_Solo1v5_King100_T600` | `W3_ArmD_TF2_s2` | 36 | 5.6% | 8.3% | 483.0/456.0 | 2.3/4.4 | 0.8/4.1 | 18.4/38.2 | 4.9/4.9 | 0.3/2.2 | 285.0 (67%) | 1/6/17/12 | Sp:8 Dip:18 Dom:2 Tim:5 |
| `Ren_Solo1v5_King100_T300` | `M13_base` | 36 | 47.2% | 47.2% | 237.0/265.0 | 4.8/4.0 | 3.4/3.4 | 69.5/39.2 | 7.1/0.8 | 0.1/1.6 | 159.0 (22%) | 2/6/0/28 | Sp:7 Dip:7 Cut:5 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmA_V3Cal` | 36 | 41.7% | 41.7% | 237.0/261.0 | 5.0/4.0 | 3.5/3.4 | 73.8/39.8 | 6.9/0.9 | 0.1/2.1 | 203.0 (31%) | 0/7/4/25 | Sp:11 Dip:7 Cut:3 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmB_MLP0` | 36 | 44.4% | 44.4% | 240.5/263.0 | 4.8/4.0 | 3.7/3.5 | 67.9/40.2 | 7.0/0.9 | 0.0/1.9 | 162.0 (31%) | 1/9/1/25 | Sp:10 Dip:9 Cut:1 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmC_TF2_s1` | 36 | 41.7% | 41.7% | 251.0/257.0 | 5.0/4.0 | 3.7/3.3 | 65.1/40.2 | 5.7/0.9 | 0.2/2.2 | 179.5 (39%) | 2/7/5/22 | Sp:13 Dip:6 Cut:2 |
| `Ren_Solo1v5_King100_T300` | `W3_ArmD_TF2_s2` | 36 | 19.4% | 19.4% | 235.0/260.5 | 5.1/3.9 | 3.6/3.5 | 70.7/38.4 | 5.1/1.2 | 0.2/2.8 | 211.5 (44%) | 0/10/6/20 | Sp:16 Dip:8 Cut:5 |

## Arm Forensic Comparison: `W3_ArmA_V3Cal` minus `M13_base`

| Cohort | N (A/B) | dTrueVic% | dScoreVic% | dT100 Cit | dT100 Wrk | dT100 Prod | dWonders | dCaps | dLost | dCapFell% | dMedCapFall | Top Failure-Mode Shift |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Ancient_Solo1v5_Deity100_T420` | 23/24 | +0.0% | +0.0% | -0.20 | -0.32 | -4.5 | -0.3 | +0.04 | +0.11 | +4.5% | +33.0 | Early Under-Expansion (T100 Cities Deficit) (+13.7pp) |
| `Ancient_Solo1v5_Emp100_T600` | 36/36 | +0.0% | +0.0% | -0.06 | -0.53 | -3.9 | -1.1 | +0.03 | +0.36 | +11.1% | -0.5 | Late-Game Prod/Pop Freeze (+13.8pp) |
| `Ancient_Solo1v5_Fair_T600` | 36/36 | -13.9% | +8.3% | -0.22 | -0.19 | -0.1 | -3.0 | +0.11 | +0.14 | +8.3% | +62.0 | Survived Yet Lost Space/Diplo Race (-27.8pp) |
| `Ancient_Solo1v5_King100_T600` | 36/36 | -5.6% | -5.6% | -0.06 | -0.28 | -2.3 | -2.8 | -0.08 | +0.56 | +11.1% | -30.0 | Survived Yet Lost Space/Diplo Race (-15.9pp) |
| `Ren_Solo1v5_King100_T300` | 36/36 | -5.6% | -5.6% | +0.19 | +0.11 | +4.2 | -0.3 | -0.06 | +0.44 | +8.3% | +44.0 | Unimproved Tiles / Worker Deficit (-21.5pp) |
