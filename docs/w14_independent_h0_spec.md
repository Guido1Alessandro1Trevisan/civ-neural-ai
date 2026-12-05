# Wave 14 — Independent City Production (`H0_CITY_PROD`) Technical Specification & Settler Legality Audit

**Goal (Wave 5 Isolation Experiment):** Move strategic city production (`H0_CITY_PROD`) out from behind Community Patch's (CP) top-16 heuristic shortlist and `base_score` residual prior into an independent neural scorer, behind runtime environment flags enabling a clean 3-arm A/B/C isolation study in one compiled binary.

---

## 1. Three-Arm Runtime Architecture (`CIV5_H0_MODE`)

| Arm | `CIV5_H0_MODE` | Candidate Set | Logit Formula | Feature Schema (`D_C = 24`) | `TRA2` `reserved` Tag |
| --- | :--- | :--- | :--- | :--- | :---: |
| **Arm A (Control)** | `0` / `incumbent` *(default)* | CP `m_Buildables` top-16 (+ slot reserve / optional W12 cal) | `base_score_i + beta[0] * delta_i` (**`0.0 ULP`** legacy exact) | Legacy H0 `c[0..23]` | `0` |
| **Arm B (Scorer Isolation)** | `1` / `indep_shortlist` | Same CP top-16 shortlist | `beta[0] * delta_i` (`base_weight = 0.0f`; CP `base_score_i` **100% ignored** at decision time, still logged in `TRA2` for audit) | Zero-CP-flavor `FillH0IndepCandFeatures` | `1` |
| **Arm C (Full Independence)** | `2` / `indep_all_legal` | **ALL legal city orders** via `CvCity::canTrain` / `canConstruct` / `canCreate` / `canMaintain` (`K <= 64`) | `beta[0] * delta_i` (`base_weight = 0.0f`; `raw_weights = 1.0f`, zero CP ranking/weights) | Identical zero-CP-flavor `FillH0IndepCandFeatures` | `2` |

**Design Invariants:**
- **Zero Binary Weight Format Break:** `struct Weights`, `WeightHeader` (64B `CVN3`), and `WeightHeaderV4` (96B `CVN4`) are **0 bytes changed**. Both `CVN3` and `CVN4` checkpoints load seamlessly across Arms A, B, and C.
- **Exact `beta[0]` Semantics in Independent Mode:** When `base_weight == 0.0f`, `logit_i = beta[0] * delta_i` (`beta[0]` clamped to `[0.5, 3.0]`, acting cleanly as logit temperature/scale; `beta[0] = 1.0` yields `logit_i == delta_i` at `0.0 ULP`). Non-finite fallback returns `0.0f` (never falls back to `out_base_scores[i]`).
- **Variable-`K` `TRA2` Backward Compatibility:** `TrajHeader` remains 20 bytes (`<IHBBBBBBff`). `MAX_CANDS` stays `16` for `H1..H7`; `H0_MAX_CANDS = 64` for `HOOK_CITY_PROD`. For `H0_MODE_INCUMBENT` and `K <= 16`, emitted `TRA2` records are **byte-for-byte identical** to original `CivNeuralPolicyV3.h`. For Arm C (`K <= 64`), `num_cands` (`uint8_t`) cleanly stores `1..64` and `reserved` (`uint8_t`) tags `H0Mode` (`0`, `1`, or `2`).

---

## 2. Settler Legality Audit (`scripts/audit_settler_legality.py`)

### 2.1 Core Civ 5 Legality vs CP Heuristic Filters (Verified Directly in `train-1` CPD Source)

**True Engine Legality (`CvCity::canTrain(UNIT_SETTLER)` + `CvPlayer::canTrainUnit(UNIT_SETTLER)`):**
1. `isMajorCiv()` (`CvPlayer.cpp:14141`) — no minor civs/barbarians.
2. `!GetPlayerTraits()->IsNoAnnexing()` (`CvPlayer.cpp:14145`) — excludes Venice (`ProductionCost >= 0`).
3. `!GAMEOPTION_ONE_CITY_CHALLENGE` (human only, `CvPlayer.cpp:14149`).
4. `!IsEmpireVeryUnhappy()` when `VERY_UNHAPPY_CANT_TRAIN_SETTLERS == 1` (`1` in CP, `0` in VP; `happy <= -10`, `CvPlayer.cpp:14230`).
5. `!IsTestCityStrategy_IsPuppetAndAnnexable(this)` (`CvCity.cpp:8684`) — puppets cannot train non-work-rate units; razing/resistance cities do not produce (`CvCity.cpp:7804`).
6. `getPopulation() >= CITY_MIN_SIZE_FOR_SETTLERS` (`2` in CP, `4` in VP; `CvCity.cpp:8723–8724`).
7. **Note:** `CvCity::canTrain` does **NOT** ban training a Settler when another Settler is in flight or when `getFoodTurnsLeft() <= 1`.

**CP Heuristic Gates That Silently Delete Legal Settlers Before H0 Sees Them (`CvCityStrategyAI.cpp` & `CvUnitProductionAI.cpp`):**
- `CvCityStrategyAI.cpp:781–783`: Drops any unit whose `m_pUnitProductionAI->GetWeight(eUnit) <= 0`.
- `CvUnitProductionAI.cpp:1077–1135` (`CheckUnitBuildSanity` for `UNITAI_SETTLE`):
  - `m_pCity->getFoodTurnsLeft() <= 1` → returns `SR_STRATEGY` (weight `<= 0`, **deleted**).
  - `ECONOMICAISTRATEGY_ENOUGH_EXPANSION` active → returns `SR_STRATEGY` (**deleted**).
  - `AICITYSTRATEGY_ENOUGH_SETTLERS` active (`iNumSettlers > 1`, or `iNumSettlers > 0 && no AI_OPERATION_FOUND_CITY` in `CvCityStrategyAI.cpp:3195–3227`) → returns `SR_BALANCE` (**deleted**).
  - Settler already standing on the city tile → returns `SR_USELESS` (**deleted**).
  - `iFlavorExpansion <= 0` (e.g., `isCapital() && numCities > 2` applies `-25`, `IsEmpireUnhappy()` applies `-10`) → returns `SR_STRATEGY` (**deleted**).
- `CvCityStrategyAI.cpp:1012–1094`: `bContinueWithCurrentBuild` inertia and `bTopChoiceIsDefenseProcess` skip H0 entirely.

### 2.2 Empirical Omission Rates Across 109 Games (`18,442` H0 Decisions)

Reproduced by `uv run python scripts/audit_settler_legality.py` under exact CP core legality (`!Venice & !Puppet & pop >= 2 & happy > -10`):

| Dataset | Games | H0 Rows | Window | Legal H0 | In List % | Natural CP % | W12 Inj % | **Omitted %** | Omit w/ `K<16` | Omit w/ `K=16` | No-Active-Settler Omit % | `pop>=4` Omit % |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`w10a_eval`** (W12 OFF) | 12 | 1,989 | `T<=60, c<4` | 254 | 52.36% | 52.36% | 0.00% | **47.64%** | **121 (100%)** | 0 | 44.12% | 31.51% |
| **`w10a_eval`** (W12 OFF) | 12 | 1,989 | `T<=80, c<6` | 377 | 54.11% | 54.11% | 0.00% | **45.89%** | **173 (100%)** | 0 | 40.24% | 35.02% |
| **`w10a_eval`** (W12 OFF) | 12 | 1,989 | `T81-160, c<6` | 866 | 23.67% | 23.21% | 0.46% | **76.33%** | 494 (74.7%) | 167 | 73.37% | 74.47% |
| **`w10a_eval`** (W12 OFF) | 12 | 1,989 | `All, c<6` | 1,664 | 25.00% | 24.64% | 0.36% | **75.00%** | 905 (72.5%) | 343 | 72.29% | 74.32% |
| **`w8d_6b_cert`** (W12 OFF) | 72 | 12,656 | `T<=60, c<4` | 1,339 | 57.88% | 57.88% | 0.00% | **42.12%** | **564 (100%)** | 0 | 40.20% | 25.31% |
| **`w8d_6b_cert`** (W12 OFF) | 72 | 12,656 | `T<=80, c<6` | 2,104 | 60.36% | 60.36% | 0.00% | **39.64%** | **827 (99.2%)** | 7 | 35.36% | 28.96% |
| **`w8d_6b_cert`** (W12 OFF) | 72 | 12,656 | `T81-160, c<6` | 5,192 | 27.89% | 27.66% | 0.23% | **72.11%** | 2,661 (71.1%) | 1,083 | 66.85% | 70.18% |
| **`w8d_6b_cert`** (W12 OFF) | 72 | 12,656 | `All, c<6` | 10,828 | 27.28% | 27.11% | 0.18% | **72.72%** | 5,563 (70.7%) | 2,311 | 69.36% | 71.71% |
| **`w9c_eval`** (W12 OFF) | 24 | 3,704 | `T<=60, c<4` | 454 | 59.03% | 59.03% | 0.00% | **40.97%** | **186 (100%)** | 0 | 39.91% | 21.24% |
| **`w9c_eval`** (W12 OFF) | 24 | 3,704 | `T<=80, c<6` | 690 | 60.87% | 60.87% | 0.00% | **39.13%** | **270 (100%)** | 0 | 36.04% | 27.01% |
| **`test_v4_2L`** (W12 ON + `ENT1`) | 1 | 93 | `T<=80, c<6` | 72 | 100.00% | **45.83%** | **54.17%** | **0.00%** *(54.17% CP-omitted)* | 0 | 0 | 0.00% | 0.00% |

**Key Audit Takeaways:**
1. **CP deletes legal Settlers on ~40%–48% of early expansion turns (`T <= 80, cities < 6`: `45.89%` in `w10a`, `39.64%` in `w8d`, `39.13%` in `w9c`, `54.17%` naturally CP-omitted in `test_v4_2L`; `T <= 60, cities < 4`: `47.64%` in `w10a`, `42.12%` in `w8d`, `40.97%` in `w9c`).**
2. **99.2%–100% of early omissions occur with `K < 16`**, proving CP's heuristic `CheckUnitBuildSanity()` / `GetWeight == 0` kills `UNIT_SETTLER` *before* the 16-candidate cap even triggers.
3. **Ground-truth `ENT1` check (`test_v4_2L`):** Even when the empire has **0 Settlers in flight** (`n_own_settlers == 0` in `ENT1`), CP naturally omitted `UNIT_SETTLER` on **43.48% (`20 / 46`)** of legal turns (and **73.08% (`19 / 26`)** when `>= 1` Settler is in flight). W12 hook calibration only patched it back in at `rawWeight = topWeight / 20` (`base_score = -2.9957`), imposing a `-3.0` logit penalty in incumbent mode.
4. **Mid/Late-Game Shortlist Saturation:** `K == 16` saturation jumps from `1.1%–1.9%` (`T <= 80`, mean `K = 6.1–6.4`) to **`26.4%–28.3%`** (`T 81–160`, mean `K = 11.8`) and **`34.8%–39.1%`** (`T > 160`, mean `K = 12.7–13.3`). Expanding `H0_MAX_CANDS` to `64` eliminates both heuristic deletion and late-game shortlist truncation.

---

## 3. Arm C All-Legal-Orders Enumeration & Zero-CP-Flavor Feature Layout

### 3.1 Direct Core Legality Enumeration (`CvCityStrategyAI.cpp`)
When `CIV5_H0_MODE=2` (`indep_all_legal`) and `Policy::IsActiveFor(pid)` is true:
- Bypasses CP's `m_BuildablesPrecheck`, `GetWeight() > 0`, `Check*BuildSanity()`, `ReweightByDuration()`, `bContinueWithCurrentBuild`, and `bTopChoiceIsDefenseProcess`.
- Enumerates every legal order directly via:
  - `ORDER_TRAIN`: `m_pCity->canTrain(eUnit, bContinue)`
  - `ORDER_CONSTRUCT`: `m_pCity->canConstruct(eBldg, vTotalBuildingCount, bContinue)`
  - `ORDER_CREATE`: `m_pCity->canCreate(eProj, bContinue)` (excluding limited projects for puppets)
  - `ORDER_MAINTAIN`: `m_pCity->canMaintain(eProc, bContinue)`
- **Stable Candidate ID:** `candId = (static_cast<int>(orderType) << 16) | (itemIndex & 0xFFFF)`.
- **Deterministic Priority Cap (`K <= 64`, Zero CP Weights):** Sorted descending by pure rule-based structural tier, then ascending `turnsToConstruct`, then ascending `candId`:
  - `600`: Victory projects (Spaceship / Utopia) and items with existing sunk production or currently at queue head.
  - `500`: Settlers, Workers, Trade units, Defense buildings (`GetDefenseModifier() > 0`), World/National Wonders.
  - `400`: Best current combat unit per domain/role (land melee, land ranged, siege, fast/mounted, naval, air) + core yield/happiness buildings.
  - `300`: Processes (`ORDER_MAINTAIN`) and remaining Projects (`ORDER_CREATE`).
  - `200`: Remaining legal buildings.
  - `100`: Remaining legal units.
- **No Spurious Self-Interrupt:** If the chosen order already matches `m_pCity`'s active queue head (`H0IsSameHeadOrder`), Arm C keeps the active order untouched and emits `H0_CONT` in `H0Q1` rather than calling `pushOrder(..., bPop=true)`.

### 3.2 Shared Zero-CP-Flavor `D_C = 24` Feature Schema (Arm B == Arm C)
Both Arm B (`indep_shortlist`) and Arm C (`indep_all_legal`) call `FillH0IndepCandFeatures(...)`:
- **Removed every CP leak:** Zero `EntryFlavor(...)` calls on `c[10]`/`c[16..21]`, zero CP MilitaryAI op/army flags on `c[4..5]`, zero CP rank index `i / 16` on `c[23]`.
- **Pure engine replacements:**
  - `c[10]` (Buildings): Pure trade route bonuses (`GetNumTradeRouteBonus`, recipient/target/distance modifiers).
  - `c[15]` (All): True city-specific `log1p(m_pCity->getProductionNeeded(...)) / 8.0` (fixes Settler XML `Cost=0`).
  - `c[16..21]` (Buildings): Pure yield + yield-modifier + maintenance + Great Work slots + defense/XP/mil-prod-mod + `GetFoodKept`/happiness stats on the exact same semantic axes as Arm A.
  - `c[16..20]` (Processes): Pure `getProductionToYieldModifier(SCI/GOLD/CULT/FAITH)` + `getDefenseValue() > 0`.
  - `c[20]` (Non-trade units) / `c[22]` (Non-wonder buildings & projects): Sibling own-city active queue counts (`otherCitiesBuildingClass / 2.0`).
  - `c[23]` (All): Sunk production progress `clamp(curProd / prodNeeded, 0, 1)` (or `isCurrentProcess` for processes).

---

## 4. Queue-Authority Audit Logging (`H0Q1` / `H0_ORDER_AUDIT`)

### 4.1 Hidden CP Subsystems That Mutate `m_orderQueue` Outside `H0`
Full audit of `cpd/CvGameCoreDLL_Expansion2/*.cpp` identified all non-H0 production queue writers:
1. **`CvCity::CheckForOperationUnits()`** (`CvCity.cpp:15581–15871`, invoked every city turn at `CvCity.cpp:2507`): calls `pushOrder(ORDER_TRAIN, ...)` with `bAppend = false` during war (silently prepending over H0's head order!) and `clearOrderQueue()` on unit investment.
2. **`CvCity::CleanUpQueue()`** (`CvCity.cpp:29831–29851`): pops orders failing `canContinueProduction()` (rival wonder completion, unit obsolescence, supply cap).
3. **`CvCityAI::AI_chooseProduction()`** (`CvCityAI.cpp:151`): directly pushes a Wonder when a Great Engineer is available, bypassing `ChooseProduction()`.
4. **`CvPlayerAI::DoUpdateSpaceshipPlan()`** (`CvPlayerAI.cpp:2901–2991`): clears queues and pushes Utopia / Spaceship parts.
5. **`CvEconomicAI`** (`CvEconomicAI.cpp:4158`) & **`CvHomelandAI`** (`CvHomelandAI.cpp:4835`): deficit building cancel / Great Engineer wonder push.

### 4.2 `H0Q1` Audit Log Format & Activation
- **Activation:** `CIV5_H0_AUDIT=1` forces on; `CIV5_H0_AUDIT=0` forces off; unset auto-enables whenever trajectory logging (`m_logFile`) is open.
- **Output Destination:** `CIV5_H0_AUDIT_LOG` if set; else sidecar `<CIV5_NN_LOG>.h0q1.tsv` (never interleaves with binary `.cvtraj`); else `stderr` when `CIV5_H0_AUDIT=1`.
- **Events Emitted (Tab-Separated `H0Q1\t<event>\t...`):**
  - `H0_REQ` / `H0_CONT`: `turn, pid, city, mode, k, idx, order, id, est_t, base, logit`
  - `Q_ENTER` / `Q_REJECT`: `turn, pid, city, mode, src, order, id, pop, app, prev_o, prev_id, matches_h0, overrode_h0`
  - `Q_COMPLETE` / `Q_INTERRUPT`: `turn, pid, city, mode, src, order, id, head, was_h0, held_t, prog_pct`
- **Tagged Caller Sources (`H0AuditSource`):** `H0_CHOOSE`, `CP_CHOOSE`, `CP_OP_UNIT`, `CP_OP_INVEST`, `CP_SNEAK_UNIT`, `CP_SNEAK_INVEST`, `CP_CLEANUP_INVALID`, `CP_REPEAT_SAVE`, `CP_CLEAR_QUEUE`, `DO_PRODUCTION`, `EXTERNAL_CP`.

---

## 5. Verification Results

1. **Patch Cleanliness (`--fuzz=0`, LF-normalized):**
   - `patch -p1 --dry-run --fuzz=0 < cpp/patches/w14_independent_h0_policy.diff` → **PASS** (`cpp/policy/CivNeuralPolicyV3.h`).
   - `patch -p1 --dry-run --fuzz=0 < cpp/patches/w14_independent_h0_cpd.diff` against exact `train-1:/home/guido/civ5-work/src-v3-pgo/cpd` → **PASS** (`CvCityStrategyAI.cpp`, `CvCity.cpp`).
2. **Standalone C++17 Test (`cpp/tests/test_w14_independent_h0.cpp`, `clang++ -std=c++17 -O2 -Wall -Wextra -Werror`):**
   - **Test 1 (Legacy Parity):** `K = 1, 2, 7, 16` incumbent mode matches unpatched `CivNeuralPolicyV3.h` at **`0.0 ULP`** on both `CVN3` and `CVN4 (2L-d64 + spatial + GTrXL + Cand-Entity Cross-Attn)`, with byte-exact `TRA2` output (`13,792 B` CVN3 / `17,872 B` CVN4).
   - **Test 2 (Zero CP Score Leakage):** `K = 16, 48, 63, 64` independent mode (`base_weight = 0.0f` and auto-resolved `H0_MODE_INDEP_ALL_LEGAL`) yields **`0.0 ULP` bit-identical logits and argmax** across all-`0.0`, adversarial `[-100, +100]`, and `NULL` `raw_weights` on both `CVN3` and `CVN4`, while still accurately logging `base_scores` for audit.
   - **Test 3 (`TRA2` Variable-`K` + `H0Q1` Audit):** Verified `K = 48` and `K = 64` `ENT1`+`TRA2` roundtrip (`14,552 B`, `reserved = 2`), env parser for `0/1/2` & `incumbent/indep_shortlist/indep_all_legal`, and `H0Q1` detection of `src=CP_OP_UNIT` `overrode_h0=1` + `Q_INTERRUPT`.
   - **Test 4 (Apple Silicon Scalar Reference Latency, CVN4 2L-d64+CE cached):** `K=16`: `498.8 µs`, `K=48`: `1381.0 µs`, `K=64`: `1889.5 µs` (on Linux GCP AVX2+FMA3, ~8–10× faster: ~`50–190 µs/decision`, `< 30 ms` per T200 player across ~150 H0 decisions).

---

## 6. Wave 5 Trainer / Parser Integration Checklist (Downstream Owners)
- Update `dataset.py` (`read_cvtraj_v2_bytes`) and `coev_episode_parser.py` to accept `1 <= num_cands <= 64` for `hook_id == 0` (keeping `16` for `H1..H7`, ragged `flat_cands` already supports variable `K` with zero wire-format redesign!).
- In `major_v4.py` / `coev_learner_server.py`: respect `base_weight = 0.0` (keyed by `CIV5_H0_MODE` / `TrajHeader.reserved` in `{1, 2}`) during PPO/BC forward pass on `H0` so training logits match C++ rollout logits at `0.0 ULP`.
