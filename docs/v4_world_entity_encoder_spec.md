# v4 Compact World-Entity Encoder — Engineering Specification

**Target Integration:** Plug-in upgrade to `CivNeuralPolicyNetV3` (`v3-SimBa`) in `src/civ_ai/civ5/models/major_v3.py` and `cpp/policy/CivNeuralPolicyV3.h` for Wave 3 (gated on Wave 2 + shortlist audit confirming world-state representation is the top bottleneck).  
**Design Goals:**
- **100% Strict Human Fog-of-War (`FoW`) Legality** in BNW / Community Patch / Vox Populi C++ (zero omniscience leaks).
- **Exact `0.0 ULP` Warm-Start from `M12`/`M13` (`CVN3`)** at step 0 with non-zero step-1 gradient flow (zero ReZero/zero-init saddle points).
- **Ultra-Fast C++14 Inference:** `< 100 µs` worst-case uncached (`~16–24 µs` amortized/decision on AVX2 via per-`(player_id, turn)` entity caching), keeping total 6-brain neural inference **`< 3.0%`** of game runtime (baseline Wave 11 profiler: `2.12%` T200 / `1.79%` T360).
- **Compact Parameter & Wire Footprint:** `+116,833` actor parameters (`+456 KB`, total `1,186,688` params = `4.53 MiB` `CVN4`), and **`+3.83%`** wire bandwidth at `500 gpm` (`+12.7 MB/s` FP32 or `+6.7 MB/s` FP16) via per-turn `ENT1` snapshot deduplication.

---

## 1. Blind-Spot Audit: What `state[48]` Cannot See Today

Verified line-by-line from `ExtractEmpireStateV2Impl` (`cpp/policy/CivNeuralPolicyV3.h` L2422–2820) and `cpp/patches/deity_eyes_v2_and_tact_micro.diff` L1–213:

- **`s[0..35]` (36 empire scalars, shared across all 7 hooks & `PlanMemoryGRU`):** `turn`, `era`, `log(cities)`, `log(pop)`, `log(sci/cult/faith/treasury/mil/numMil/score)`, `goldRate`, `happy`, `supplyRatio`, `numTechs`, `numPolicies`, `warMajorRatio`, `landDef`, `navalDef`, `numMil/recMil`, `coastalShare`, `avgPop`, `numWonders`, `csAllies`, `relCities`, `navalCombatShare`, `uuEraActive/Next`, `isGoldenAge`, `isUnhappy`, plus 3 opponent aggregates (`s[12]=techGap` max over met civs, `s[17]=borderThreat` max over neighbors, `s[35]=nearestMilRatio` clamped `[-2, +2]`).
- **`s[36..47]` (12 overloaded tail scalars):**
  - When `pCity != NULL` (`H0_CITY_PROD`, `H6_TACTICAL_TEMPO`): **only the single active city** (`scoreRatio, isCap, isCoastal, isUnderSiege, pop, prodPT, foodPT, dmgFrac, puppet/cityDanger, str/maxLocalNeed, hasGarrison, sciCultPT`).
  - When `pCity == NULL` (`H1..H5`, non-city `H6`): global rank, score ratio, nearest military ratio, border threat, Tradition/Progress/Authority policy counts, empire-wide `rangedShare`, `siegeShare`, `workerTradeRatio`, `dupLuxTypes`, and happiness margin.

### Seven Concrete World-State Blind Spots

| # | Blind Spot in `s[48]` | Verified C++ Root Cause | Gameplay Failure Mode |
|---:| :--- | :--- | :--- |
| 1 | **Non-active own cities** | `H0` sees only `pCity`; `H1..H5` see **0** cities (`pCity == NULL`). | Capital queues a Wonder while frontier City #3 is at `35% HP` with no walls/garrison; or 3 cities simultaneously queue Settlers/Workers without seeing sibling queues (`turns_to_prod`) or per-city net food surplus (`s[42]` logs gross `foodPT`, not net surplus after `2*pop` consumption). |
| 2 | **Per-opponent identity & multi-front war** | All met opponents (`<= 5`) collapse into 3 max scalars (`s[12], s[17], s[35]`); `s[35]` clamps `log(oMil/myMil)` to `[-2, +2]` (saturates at `7.4×`). | Cannot distinguish a `10×` vs `30×` Deity army; cannot tell if the #1 tech/victory runaway is our friendly neighbor or a distant civ across the map; blind to 2-front encirclement vs 1-front war. |
| 3 | **Front-line unit composition & spatial geometry** | `H0` has no army-composition slots in `s[48]`; `H1..H5` only have global `rangedShare`/`siegeShare` (`s[43..44]`) with **zero coordinates/distances/HP**. | Cannot see an enemy siege carpet 2 hexes from a frontier city, a damaged friendly army retreating, or whether Settlers/Workers are already in flight near the frontier. |
| 4 | **Revealed enemy & City-State cities** | Zero representation of foreign/CS cities in `s[48]`. | `H0`/`H1`/`H3`/`H4` cannot see weak coastal enemy capitals, walled chokepoints, enemy city HP during an ongoing siege, or allied/quest-active City-States. |
| 5 | **Per-opponent victory-condition races** | Only `scoreRatio` (`s[36/37]`, polluted by Wonder points) and `maxMetEnemyTechs` (`s[12]`). | Blind to rival Spaceship parts (Science), Tourism influence count (Culture), World Congress delegate share (Diplomatic), and Original Capitals held (Domination). |
| 6 | **Border troop massing & surprise-war telegraphing** | `borderThreat` (`s[17]`) reads static diplomatic approach + proximity enum (`0..4`), not live visible troops near borders. | Misses a "Friendly/Deceptive" Deity neighbor stacking 8 visible units on our border 2 turns before a surprise DoW. |
| 7 | **Cross-entity relational reasoning** | Flat MLP trunk cannot attend across entities or match candidates (`H0/H3/H4/H5/H6`) to specific cities/opponents/units. | Cannot directly link a candidate (`Attack City X`, `Peace with Civ Y`, `Build Walls/Crossbow`) to the exact entity driving urgency. |

---

## 2. Compact World-Entity Schema (100% Strict Human FoW-Legal)

Each player-turn snapshot contains **3 fixed-stride entity sets** capped at **`L_max = 12 + 5 + 16 = 33` tokens** (`464` floats max; `~280` floats typical mid-game `L ≈ 20`). All widths are multiples of 4 (`16, 16, 12`) for zero-padding SSE4.1/AVX2 loads.

### 2.1 Visible Cities (`K_city <= 12`, `D_CITY = 16`)

**Inclusion & Deterministic Selection Order:**
1. **Own cities** (`pPlayer->firstCity` .. `nextCity`): up to 8 slots — capital first, then descending `(isUnderSiege ? 10.0 : 0.0) + cachedCityDanger/maxHP`, then descending `population`, tie-break `GetID()`.
2. **Revealed met enemy-at-war cities** (`kMyTeam.isHasMet(ownerTeam) && kMyTeam.isAtWar(ownerTeam) && pCity->plot()->isRevealed(eMyTeam, false)`): up to 4 slots (or filling remaining budget to 12), sorted ascending `dist_to_own_city`, tie-break `IsOriginalMajorCapital()`, `GetID()`.
3. **Remaining revealed met major (peace) & met City-State cities** (`isHasMet && plot->isRevealed(eMyTeam, false)`): sorted by `(isCS && hasActiveQuest) > isCSAlly > ascending dist_to_own_city`, filling up to `K_city = 12`.

| Idx | Feature | Own City (`bOwn`) | Revealed Foreign / CS City (`!bOwn`) | Strict BNW/CP C++ Source & FoW Audit |
|---:| :--- | :--- | :--- | :--- |
| 0 | `is_own` | `1.0` | `0.0` | Own city indicator. |
| 1 | `is_cs` | `0.0` | `kOwner.isMinorCiv() ? 1.0 : 0.0` | Public once `isHasMet && isRevealed`. |
| 2 | `relation_status` | `0.0` | Major: `-1.0` war, `+1.0` DoF/DP, `0.0` peace. CS: `+1.0` ally, `+0.5` friend, `-0.5` neutral/other-ally, `-1.0` war. | `IsAtWar`, `IsDoFAccepted`, `IsHasDefensivePact`, `GetMinorCivAI()->IsAllies/IsFriends` (public Diplomacy UI). |
| 3 | `is_visible` | `1.0` | `pCity->plot()->isVisible(eMyTeam) ? 1.0 : 0.0` | Explicit FoW visibility flag so the network knows whether live combat fields (`7,8,9,13`) are observed vs fogged. |
| 4 | `is_capital` | `pCity->isCapital()` | `pCity->isCapital() \|\| pCity->IsOriginalMajorCapital()` | Visible star icon on revealed city banner. |
| 5 | `is_coastal` | `pCity->isCoastal()` | `pCity->isCoastal()` | Terrain visible once `isRevealed`. |
| 6 | `pop_log` | `ClampF(log1p(pop) / 4.0, 0, 2)` | `ClampF(log1p(pop) / 4.0, 0, 2)` | Shown on revealed city banner in Civ 5 UI. |
| 7 | `hp_frac` | `1.0 - dmg / maxHP` | `bVis ? (1.0 - dmg / maxHP) : 1.0` | **Strict `isVisible(eMyTeam)` gate.** Never reads fogged damage. |
| 8 | `defense_norm` | `ClampF(getStrengthValue() / 5000.0, 0, 2)` | `bVis ? ClampF(getStrengthValue() / 5000.0, 0, 2) : 0.0` | **Strict `isVisible(eMyTeam)` gate.** |
| 9 | `threat_near` | `ClampF(GetCachedCityDanger(c)/maxHP + 0.5*isUnderSiege(), 0, 2)` | `bVis ? ClampF(ownCombatUnitsWithin3 / 4.0, 0, 2) : 0.0` | Own: player's own `CvDangerPlots` (FoW-safe). Foreign: count of own combat units within 3 hexes (strictly known). |
| 10 | `food_surplus` | `ClampF((foodPT - pop * foodPerPop) / 10.0, -2, 2)` | `0.0` | **Own city only** (`getYieldRateTimes100(YIELD_FOOD)*0.01f - pop * GD_INT_GET(FOOD_CONSUMPTION_PER_POPULATION)`). Zero foreign economy peek. |
| 11 | `prod_rate` | `ClampF(log1p(max(0, prodPT)) / 4.0, 0, 2)` | `0.0` | **Own city only** (`getYieldRateTimes100(YIELD_PRODUCTION)*0.01f`). |
| 12 | `turns_to_prod_or_quest` | `ClampF(log1p(max(0, getProductionTurnsLeft())) / 4.0, 0, 2)` | `isCS && hasActiveQuestFor(myId) ? 1.0 : 0.0` | Own: own queue. CS: `GetMinorCivAI()->IsActiveQuestForPlayer(myId, ...)` (public CS quest UI). Foreign major: `0.0` (never peeks foreign production!). |
| 13 | `has_wall` | `GetBuildingDefense() > 0 ? 1.0 : 0.0` | `(bVis && GetBuildingDefense() > 0) ? 1.0 : 0.0` | **Strict `isVisible(eMyTeam)` gate** (walls render visually on visible city tile). |
| 14 | `dist_to_cap` | `ClampF(plotDistance(c, myCap) / 30.0, 0, 2)` | `ClampF(plotDistance(c, myCap) / 30.0, 0, 2)` | Map coords known once `isRevealed`. |
| 15 | `dist_to_nearest_enemy` | `ClampF(minDistToRevealedHostileOrMajorCity / 30.0, 0, 2)` (`1.5` if none) | `ClampF(minDistToOwnCity / 30.0, 0, 2)` | Computed **strictly** over revealed plots only. |

### 2.2 Met Opponents (`K_opp <= 5`, `D_OPP = 16`)

**Inclusion & Ordering:** Only alive major civs `eOther != myId` with **`kMyTeam.isHasMet(kOther.getTeam()) == true`**. Unmet civs are strictly excluded (`mask = 0`). On 6-player maps all 5 opponents fit; on larger maps, sort descending by `(isAtWar ? 1000 : 0) + prox * 100 + score`, tie-break `PlayerID`.

| Idx | Feature | Formula & Normalization | Strict BNW/CP C++ Source & FoW Audit |
|---:| :--- | :--- | :--- |
| 0 | `mil_ratio_uncapped_log` | `ClampF(log((oMil + 1) / (myMil + 1)), -4.0, 4.0) / 2.0` | Covers `0.018×` to `54.6×` (fixes `s[35]`'s `7.4×` Deity saturation). Advisor/Demographics military strength for met civs (already in `CivNeuralPolicyV3.h` L2561 & `CivDiploPolicy.h` L1692). |
| 1 | `tech_delta` | `ClampF((oTechs - myTechs) / 15.0, -2, 2)` | `GetNumTechsKnown()` — public Score/Literacy breakdown for met civs (`CivNeuralPolicyV3.h` L2557). |
| 2 | `score_ratio_log` | `ClampF(log((oScore + 1) / (myScore + 1)), -3.0, 3.0) / 1.5` | Public scoreboard (`GetScore()`). |
| 3 | `cities_norm` | `ClampF(log1p(kOther.getNumCities()) / 3.0, 0, 2)` | Public Diplomacy Trade screen & Score breakdown for met civs. |
| 4 | `dist_to_border` | `ClampF(minDistOwnToRevealedOppCity / 30.0, 0, 2)` (fallback `1.5 - 0.3*prox` if no opp city revealed) | Computed **strictly** from `plot->isRevealed(eMyTeam, false)` cities; fallback uses `GetProximityToPlayer(eOther)`. |
| 5 | `at_war` | `pDiplo->IsAtWar(eOther) ? 1.0 : 0.0` | Public diplomatic state. |
| 6 | `war_score_or_ww` | `at_war ? ClampF(pPlayer->GetWarScore(eOther) / 100.0, -1, 1) : 0.0` | Verified `CvPlayer::GetWarScore(eOther)` (public War Overview UI; `#ifdef MOD_BALANCE_VP` can optionally blend `GetWarWeariness`). |
| 7 | `diplo_stance` | `+1.0` DoF/DP; `-1.0` denounced (`IsDenouncedPlayer \|\| IsDenouncingPlayer`); else public `GetSurfaceApproach` (`+0.35` Friendly, `0.0` Neutral, `-0.45` Guarded/Hostile). | Strictly public diplomacy banner (**never** reads opponent's hidden internal `GetCivApproach`!). |
| 8 | `opp_memory_net` | `ClampF(0.5 * (om.trust - om.grudge) - 0.25 * om.fear, -1, 1)` | Reads Wave 9/11 FoW-audited `CivDiploNN::GetOpponentMemory(myId, eOther)`. |
| 9 | `troops_on_border` | `ClampF(visibleOppCombatWithin6OfOwnCities / 8.0, 0, 2)` | **Strict live vision:** counts ONLY `u->plot()->isVisible(eMyTeam) && !u->isInvisible(eMyTeam, false)` combat units within 6 hexes of any own city. |
| 10 | `wonder_count` | `ClampF(kOther.GetNumWonders() / 8.0, 0, 2)` | Public Wonder notifications & Global Politics UI. |
| 11 | `opp_other_wars` | `ClampF(numMetThirdMajorsAtWarWithOther / 3.0, 0, 2)` | Counts wars only against third civs we have met (public Global Politics screen). |
| 12 | `vic_prox_sci` | `0.5 * ClampF(oTechs / max(1, totalTechs), 0, 1) + 0.5 * ClampF(spaceshipParts / 6.0, 0, 1)` | Tech count (Score/Literacy) + `GET_TEAM(kOther.getTeam()).GetProjectCount(ePart)` (globally announced on completion). |
| 13 | `vic_prox_cul` | `ClampF(kOther.GetCulture()->GetNumCivsInfluentialOn() / max(1, aliveMajors - 1), 0, 1)` | Public Culture Victory → Influence by Player UI. |
| 14 | `vic_prox_dip` | `pLeague ? ClampF(votes / max(1, votesForWL), 0, 1) : ClampF(metCSAlliesOfOther / 6.0, 0, 1)` | Public World Congress delegate table (`CvLeague::GetRemainingVotesForMember`) / met CS ally banners. |
| 15 | `vic_prox_dom` | `ClampF(origCapitalsHeldByOther / max(1, totalOrigMajors), 0, 1)` | Public Victory Progress → Domination UI (counts original major capitals held by `eOther`). |

### 2.3 Top Visible Tactical/Strategic Units (`K_unit <= 16`, `D_UNIT = 12`)

**Inclusion & FoW Gate:**
- **Own units** (up to 8 slots, backfilling unused enemy slots up to 16): always known. Priority favors up to 2 active Settlers (`isFound()`), up to 2 Workers/Trade units, then front-line combat units sorted descending by `strength * (1.0 + 2.0 / max(1, distToNearestThreat)) + (isSiege ? 30 : 0) + (isRanged ? 15 : 0)`, tie-break `GetID()`.
- **Visible enemy / barbarian / hostile-neighbor units** (up to 8 slots, backfilling unused own slots up to 16): scanned over alive met players + `BARBARIAN_PLAYER`, **strictly gated on `u->plot() != NULL && u->plot()->isVisible(eMyTeam) && !u->isInvisible(eMyTeam, false)`** (blocks fogged units, hidden submarines, and stealth units). Filtered to enemies at war, barbarians within 8 hexes of own cities/units, or hostile/guarded neighbors within 6 hexes of own cities; sorted descending by `(isAtWar ? 100 : 0) + strength / max(1, distToOwnCity) + (isSiege ? 30 : 0) + (isSettler ? 20 : 0)`, tie-break `GetID()`.

| Idx | Feature | Formula & Normalization | Strict BNW/CP C++ Source & FoW Audit |
|---:| :--- | :--- | :--- |
| 0 | `own_vs_enemy` | `+1.0` own; `-1.0` enemy at war / barbarian; `-0.5` visible neutral/guarded foreign | Strict `isVisible && !isInvisible` gate for all non-own units. |
| 1 | `is_melee_or_mounted` | `1.5` fast/mounted land (`moves >= 3`), `1.0` other land melee, `0.0` else | Visible unit type. |
| 2 | `is_ranged` | `1.0` if `IsCanAttackRanged() && !isSiege && domain != DOMAIN_AIR` | Visible unit type. |
| 3 | `is_siege` | `1.0` if `AI_getUnitAIType() == UNITAI_CITY_BOMBARD` | Visible unit type. |
| 4 | `is_naval_or_air` | `+1.0` `DOMAIN_SEA`, `+0.5` `isEmbarked()`, `-1.0` `DOMAIN_AIR`, `0.0` land | Visible unit domain. |
| 5 | `is_settler` | `u->isFound() ? 1.0 : 0.0` | Visible unit type. |
| 6 | `is_worker_or_gp` | `+1.0` worker/trade unit, `-1.0` Great General/Admiral/GP, `0.0` else | Visible unit type. |
| 7 | `hp_frac` | `ClampF(GetCurrHitPoints() / max(1, GetMaxHitPoints()), 0, 1)` | Visible unit health bar. |
| 8 | `strength_ratio` | `ClampF(max(GetBaseCombatStrength(), GetBaseRangedCombatStrength()) / max(10.0, 10.0 + 10.0 * myEra), 0, 2.5)` | Public base unit combat strength normalized by current era reference. |
| 9 | `dist_to_own_city` | `ClampF(minDistToOwnCity / 25.0, 0, 2)` | Known coordinates once visible. |
| 10 | `dist_to_enemy_city` | `ClampF(minDistToRevealedEnemyOrHostileCity / 25.0, 0, 2)` (`1.5` if none revealed) | Computed strictly from revealed cities only. |
| 11 | `local_cluster_density` | `ClampF(visibleSameSideCombatWithin2Hexes / 5.0, 0, 2)` | Distinguishes a lone unit from a stacked carpet; counts strictly over visible units only. |

> **FoW Guarantee Summary:** Zero calls to unmet civ state, zero reads of enemy internal `GetCivApproach`, zero reads of fogged city HP/defense/walls/garrison, zero reads of foreign city yields/production queues, and every non-own unit is double-gated on `plot->isVisible(eMyTeam) && !u->isInvisible(eMyTeam, false)`.  
> *(Extensibility note: an optional 4th token type `K_site <= 4` for revealed unsettled settle-sites / unimproved-tile clusters can be appended cleanly in v4.1 via the reserved header slots without altering existing weights.)*

---

## 3. Neural Architecture & Exact `0.0 ULP` Warm-Start from `M12`/`M13`

### 3.1 `WorldEntityEncoderV4` (`d_e = 64`, `H_e = 4`, `d_head = 16`, `d_ff_e = 128`)

```text
  x_city [L_c<=12, 16] ─► Linear(16→64) ─► RMSNorm ─► SiLU ─┐
  x_opp  [L_o<=5,  16] ─► Linear(16→64) ─► RMSNorm ─► SiLU ─┼─► concat E_0 [L<=33, 64]
  x_unit [L_u<=16, 12] ─► Linear(12→64) ─► RMSNorm ─► SiLU ─┘
                                                                       │
                 ┌─────────────────────────────────────────────────────┘
                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1× Pre-RMSNorm Entity Transformer Block (computed ONCE/player-turn) │
  │  • E_a = E_0 + W_o(MHA_4h(RMSNorm(E_0), mask))         [L, 64]      │
  │  • E_1 = E_a + W_2(SiLU(W_1(RMSNorm(E_a))))  (64→128→64) [L, 64]    │
  │  • E_1n = RMSNorm_pool(E_1)                             [L, 64]     │
  └──────────────────────────┬───────────────────────────┬──────────────┘
                             │                           │
         (A) Set-Transformer PMA Pool (ONCE/turn)        │ (B) Cached K_ce, V_ce (ONCE/turn)
             4 learned seeds Q_pool [4, 64]              │     K_ce = W_cek @ E_1n [L, 64]
             K_p = W_kp @ E_1n, V_p = W_vp @ E_1n        │     V_ce = W_cev @ E_1n [L, 64]
             4-head masked SDPA → [4, 64] → flat [256]   │
             → Linear(256→64) → RMSNorm → e_ctx [64]     │
                             │                           │
      ┌──────────────────────┼──────────────┐            │
      ▼ (Zero-Init)          ▼ (Zero-Init)  ▼ (Detached) ▼ (ReZero gamma_ce = 0.0)
  SimBa Trunk Input     PlanMemoryGRU   Critic Value   Candidate-to-Entity Cross-Attn
  x = W_in x_s          g, c +=         (train-only)   Q_ce = W_ceq @ RMSNorm(h_c) [K, 64]
    + W_ent_trunk e_ctx W_me_{g,c} e_ctx + W_v e_ctx   h_c += gamma_ce * W_ceo(SDPA(Q_ce, K_ce, V_ce))
    [224, 64] (= 0)     [32, 64] (= 0)  (zero leak)    (skipped in C++ when gamma_ce == 0.0f)
```

**Why 1 Transformer Block + 4-Seed PMA + Cached Candidate-Entity Cross-Attention:**
1. **Relational Context (`E_1`):** Full masked self-attention across all `L <= 33` entities lets every city attend to nearby enemy siege units and hostile neighbors simultaneously before pooling.
2. **No Mean-Pool Washout (`4-Seed PMA`):** Mean pooling dilutes one besieged frontier city across 11 peaceful cities. Four learned Set-Transformer seed queries (`Q_pool [4, 64]`) extract orthogonal global summaries (threat, economy, rival race, army posture) into `e_ctx [64]`.
3. **Direct Candidate Grounding (`Cand-Entity Cross-Attn`):** In `H0`, `H3`, `H4`, `H5`, and `H6`, each candidate `h_c[i]` attends directly to the relevant contextualized entity tokens `E_1` (using `K_ce, V_ce` precomputed **once per turn**).
4. **Empty-Set Safety:** If `L == 0` (cannot occur in normal play since Turn 0 has Settler + Warrior, but guarded for synthetic tests), `e_ctx = 0` and candidate cross-attention is bypassed cleanly (`0` NaN risk).

### 3.2 Exact `0.0 ULP` Warm-Start & Zero Saddle-Point Proof

When initializing `CivNeuralPolicyNetV4` from an `M12`/`M13` `CVN3` checkpoint (`upgrade_v3_to_v4`):
- **All `1,069,855` v3 weights** (`beta`, `civ_emb`, `plan_gru`, `state_in`, `state_blocks`, `final_rms`, `film_proj`, `cand_attn`, `hooks[0..6]`) are copied bit-identically.
- **`WorldEntityEncoderV4`** (`type_in`, `sa_block`, `ffn_block`, `pma_pool`, `W_cek`, `W_cev`, `W_ceq`, `W_ceo`) is initialized with standard **non-zero** Kaiming/Xavier weights (`gain=0.5`), producing unit-RMS `e_ctx` and non-zero `W_ceo(ctx_ce)` immediately.
- **Exactly 4 gate/projection tensors are strictly zero-initialized:**
  1. `W_ent_trunk [224, 64]` (`bias=False`) `= 0.0` → `W_ent_trunk @ e_ctx == +0.0f` → `x + 0.0f == x` (**`0.0 ULP`**).
  2. `W_me_g [32, 64]`, `W_me_c [32, 64]` `= 0.0` → `PlanMemoryGRU` pre-activations shift by `+0.0f` (**`0.0 ULP`**).
  3. `gamma_ce [1] = 0.0` → `h_c + 0.0f * out == h_c` (**`0.0 ULP`**, and C++ short-circuits `if (gamma_ce != 0.0f)`).
  4. `value_head.entity_val_proj [256, 64]` (`bias=False`, training-only) `= 0.0` → critic value shift `== 0.0`.
- **No Saddle Point:** Because `e_ctx != 0` and `W_ceo(ctx_ce) != 0`, on **update step 1**, `∂L/∂W_ent_trunk = (∂L/∂x) e_ctxᵀ ≠ 0`, `∂L/∂W_me ≠ 0`, and `∂L/∂gamma_ce = ⟨∂L/∂h_c, W_ceo(ctx_ce)⟩ ≠ 0`. From **update step 2 onward**, full gradients flow cleanly into every `WorldEntityEncoderV4` parameter. *(Tip: give `actor_entity_parameters()` a `1.5×–2.0×` LR multiplier for the first 50 updates alongside `actor_fast_parameters()`.)*

### 3.3 Exact Parameter Count, FLOPs & C++ Latency Budget

| Component | Exact Formula | Added Floats | Added Bytes |
| :--- | :--- | ---: | ---: |
| Type Embeddings (`city, opp, unit`) | `(64·16+128) + (64·16+128) + (64·12+128)` | `3,200` | `12.5 KB` |
| Entity Self-Attn (`4h, d_e=64`) | `64 + 4·(64·64)` | `16,448` | `64.3 KB` |
| Entity FFN (`64 → 128 → 64`) | `64 + (128·64+128) + (64·128+64)` | `16,640` | `65.0 KB` |
| 4-Seed PMA Pool (`256 → 64`) | `64 + 4·64 + 2·64² + (64·256+64) + 64` | `25,024` | `97.8 KB` |
| Zero-Init Trunk Residual (`W_ent_trunk`) | `224 · 64` | `14,336` | `56.0 KB` |
| Zero-Init GRU Residual (`W_me_g, W_me_c`) | `2 · 32 · 64` | `4,096` | `16.0 KB` |
| **Subtotal (Trunk + GRU only)** | | **`79,744`** | **`311.5 KB`** |
| Cand-to-Entity Cross-Attn (`ReZero`) | `224 + 2·64² + 64·224 + 224·64 + 1` | `37,089` | `144.9 KB` |
| **Total v4 Added Actor Params** | **`+10.92%` vs v3 (`1,069,855`)** | **`116,833`** | **`456.4 KB`** |
| **Total v4 Actor (`CVN4`)** | `1,069,855 + 116,833` (+ 96B hdr) | **`1,186,688`** | **`4,746,848 B` (`4.53 MiB`)** |

**Exact Compute & Latency Profile (calibrated to Wave 11 profiler `experiments/profile_train1_w11.json`):**

| Workload (`K = 8` cands) | MACs | FLOPs | Est. AVX2 Latency (GCP) | Est. SSE4.1 Latency (Mac/Win) |
| :--- | ---: | ---: | ---: | ---: |
| **Baseline `v3-SimBa`** (state miss + head) | `1,234,240` | `2.468 M` | `~56 µs` *(measured avg)* | `~105 µs` |
| **v4 Entity Extract** (`ExtractWorldEntities`, **1×/turn**) | — | — | `~4 µs/turn` (`0.4 µs` amort.) | `~5 µs/turn` |
| **v4 Entity Encode + Cache** (`L = 20` typ, **1×/turn**) | `1,097,216` | `2.194 M` | `~42 µs/turn` (`4.2 µs` amort.) | `~85 µs/turn` |
| **v4 Entity Encode + Cache** (`L = 33` max, **1×/turn**) | `1,842,816` | `3.686 M` | `~68 µs/turn` (`6.8 µs` amort.) | `~135 µs/turn` |
| **v4 Cand-Entity Cross-Attn** (`L = 20..33`, per decision) | `250K–263K` | `0.50–0.53 M` | `~11–14 µs/dec` (`0 µs` if `γ=0`) | `~22–28 µs/dec` |
| **Total v4 Added Latency (Amortized, ~10 dec/turn)** | **`360K–447K`** | **`0.72–0.90 M`** | **`~16–22 µs/dec`** (`< 100 µs` worst cold!) | **`~31–42 µs/dec`** |

**Game Runtime Impact (from `experiments/profile_train1_w11.json`):**
- **T200 (6 NN seats, `33.44 s` unprofiled):** Baseline 6-brain neural inference = `2.12%` (`CivNN` = `1.96%`). With v4 full (including cand-entity cross-attn), `CivNN` rises by `+0.50%–0.65%` → **`2.46%–2.61%`**, total 6-brain neural inference = **`2.62%–2.77%` (`< 3.0%` target!)**.
- **T360 (6 NN seats, `101.64 s` unprofiled):** Baseline 6-brain neural inference = `1.79%` (`CivNN` = `1.65%`). With v4 full → **`2.22%–2.39%` (`< 2.5%`!)**.
- **C++ Cache Architecture:** Heap-allocated `EntityCacheEntry m_entityCache[NN_MAX_PLAYERS]` inside `Policy` (`~20 KB/player`, zero stack bloat, zero hot-path `malloc`), keyed by `(wPtr, cacheGen, turn, numCities, numUnits, warMajor)` — caches `e_ctx[64]`, precomputed `ent_trunk_bias[224]`, and `K_ce[33][64], V_ce[33][64]`. `StateCacheEntry` mixes `entHash` (FNV-1a of snapshot) + `memcmp(e_ctx)` for 100% collision-free bit-exactness.

---

## 4. Backward-Compatible Binary Formats (`CVN4`, `ENT1`+`TRA2`, `COEV2BIN`)

### 4.1 Weight Binary (`CVN4` — Exact Superset of `CVN3`)

- **Dual Loader in `CivNeuralPolicyV3.h` & Python:**
  - If `hdr.magic == "CVN3"` (`0x334E5643`, `version == 3`, 64B header): load `1,069,855` floats, set `m_hasEntityEncoder = false`, zero all entity weights → **`0.0 ULP` legacy `M12`/`M13` mode**.
  - If `hdr.magic == "CVN4"` (`0x344E5643`, `version == 4`, **96B header** = exact 64B `CVN3` header + `8 × uint32` extension `[k_city_max(12), d_city(16), k_opp_max(5), d_opp(16), k_unit_max(16), d_unit(12), d_e(64), ent_flags(bit0=has_cand_xattn, bit1=has_gru_ent)]`):
    - Floats `0 .. 1,069,854`: **bit-identical `CVN3` block**.
    - Floats `1,069,855 .. 1,186,687`: contiguous `EntityWeightsV4` block (`type_in` → `sa_block` → `ffn_block` → `pma_pool` → `W_ent_trunk` → `W_me_g, W_me_c` → `cand_ent_xattn`).
- **SIMD & Lockstep Rules:** `D_CITY=16, D_OPP=16, D_UNIT=12, D_E=64, H_E=4, D_HEAD_E=16, D_FF_E=128` reuse `CivNeuralPolicyV3.h`'s exact `Dot4RowsSSE` (macOS/Windows, zero FMA, 100% MP lockstep) and `Dot4RowsAVX2` (Linux training fleet).

### 4.2 Trajectory Stream (`ENT1` + `TRA2`) & `COEV1BIN` Schema v2 Wire Format

**Key Optimization — Per-`(player_id, turn)` Deduplication:** A T200 game has `~11,800` Major decisions (`~30,000` at T360) across only `~1,100` active player-turns (`~1,950` at T360) — a **`10.7×`–`15.4×` deduplication factor**.

1. **On-Disk `.cvtraj` (Zero Change to `TRA2` Record Layout):**
   - Whenever a primary player's cached entity snapshot is newly extracted/invalidated (typically **1× per `(player_id, turn)`**), C++ emits one ragged `ENT1` record immediately before the `TRA2` decision record:
     - `EntTrajHeader` (16B packed `<IHBBBBHI`): `magic("ENT1"=0x31544E45)`, `turn(u16)`, `player_id(u8)`, `n_city(u8)`, `n_opp(u8)`, `n_unit(u8)`, `flags(u16)`, `snap_seq(u32)`.
     - Payload (float32, ragged): `cities[n_city * 16]`, `opps[n_opp * 16]`, `units[n_unit * 12]`.
     - **Size per `ENT1` record:** `16 + 4*(16·n_city + 16·n_opp + 12·n_unit)` bytes = **`1,136 B`** typical (`L=20`), **`1,872 B`** max (`L=33`).
   - Subsequent `TRA2` records on the same player-turn stay **100% unchanged (20B header + existing payload)**. `read_cvtraj_v2_bytes_ragged()` scans `"ENT1"` and `"TRA2"` sequentially, building `step_to_snap[N_steps]` (`int32`).
   - Flag `CIV5_NN_LOG_ENTITIES=1` allows logging `ENT1` even while running `M12`/`M13` `CVN3` weights (enabling offline data collection / BC warmup).
2. **Wire Format (`COEV1BIN` `schema_version = 2`, Backward-Compatible):**
   - `unpack_episode_coev1()` accepts both `schema_version == 1` (sets entity fields `None`) and `schema_version == 2` (`has_entities: true`), adding 7 8-byte-aligned zero-copy ragged arrays to the JSON manifest:
     `step_to_snap [N_steps] i4`, `ent_{city,opp,unit}_offsets [N_snap+1] i8`, `ent_cities_flat [Σn_c, 16] f4`, `ent_opps_flat [Σn_o, 16] f4`, `ent_units_flat [Σn_u, 12] f4`.
   - **GPU Batch Efficiency:** `_assemble_major_tensors` expands ONLY `unique_snaps = np.unique(step_to_snap[keep_idx])` (`~25K` snapshots per `250K`-step batch = **`46 MB` VRAM**), running `WorldEntityEncoderV4` **10× fewer times** than per-step encoding!

### 4.3 Verified Bandwidth & RAM Delta at `500 gpm`

Measured Wave 11 baseline (`experiments/profile_train1_w11.json`, 6 NN seats): `T200 COEV1BIN = 26.27 MB` (`cvtraj = 11.37 MB`), `T360 COEV1BIN = 71.71 MB` (`cvtraj = 29.55 MB`), 70/30 mix = `39.90 MB/game`.

| Metric | Baseline (`COEV1BIN` v1) | + v4 Dedup Ragged (`fp32`, default) | + v4 Dedup Ragged (`fp16`, optional) | *(Contrast: Naive Un-Deduped Per-Step Padded `fp32`)* |
| :--- | ---: | ---: | ---: | ---: |
| **T200 `.cvtraj` disk** | `11.37 MB` | `+1.19 MB` typ (`+1.96 MB` max) | — | *`+20.89 MB` (+184%)* |
| **T200 wire (`COEV2`)** | `26.27 MB` | **`+1.23 MB` (`+4.7%`)** | `+0.65 MB` (`+2.5%`) | *`+20.89 MB` (+80%)* |
| **T360 wire (`COEV2`)** | `71.71 MB` | **`+2.22 MB` (`+3.1%`)** | `+1.18 MB` (`+1.6%`) | *`+53.10 MB` (+74%)* |
| **Fleet Wire @ `500 gpm` (70/30 mix)** | `332.5 MB/s` (`2.66 Gbps`) | **`+12.7 MB/s` (`+0.102 Gbps`, `+3.83%`)** | `+6.7 MB/s` (`+0.054 Gbps`, `+2.02%`) | *`+254.6 MB/s` (+76.6%)* |
| **Learner Replay Ring (2,000 games RAM)** | `~80 GB` | **`+3.06 GB` (`< 1.8%` of 170–240 GB)** | `+1.60 GB` | *`+61.1 GB`* |

FP32 deduplicated ragged storage adds only **`+3.83%`** wire bandwidth (`+0.102 Gbps` at `500 gpm`) while preserving exact FP32 C++↔Python parity with zero quantization error.

---

## 5. Implementation Map & Gate-0 Parity Test Plan

### 5.1 Exact Files to Edit

| Layer | File | Change Summary | Est. LOC |
| :--- | :--- | :--- | ---: |
| **C++ Core** | `cpp/policy/CivNeuralPolicyV3.h` *(installed as `CivNeuralPolicyV2.h` via `apply_all5.sh`)* | Add `WeightHeaderV4`, `EntityWeightsV4`, `WorldEntitySnapshot`, `ExtractWorldEntitiesCached()`, `EncodeWorldEntities()`, `ApplyCandEntityCrossAttention()`, `EntityCacheEntry`, `ENT1` writer, dual `CVN3`/`CVN4` loader. | `~480` |
| **C++ Hooks** | `cpp/patches/w12_v4_world_entities.diff` (`CvCityStrategyAI.cpp`, `CvTechAI.cpp`, `CvPolicyAI.cpp`, `CvMilitaryAI.cpp`, `CvDiplomacyAI.cpp`, `CvPlayer.cpp`, `CvTacticalAI.cpp`) | Pass `CivNN::ExtractWorldEntitiesCached(pPlayer)` pointer into existing `SelectAction` / `LogBaselineDecision` calls at all 7 Major hooks (default `NULL` preserves backward compat). | `~65` |
| **Python Model** | `src/civ_ai/civ5/models/major_v3.py` *(or `major_v4.py`)* | Add `WorldEntityEncoderV4`, `CandEntityCrossAttention`, `CivNeuralPolicyNetV4` (subclass/extension of V3), `serialize_cvnn_v4_bytes`, `load_cvnn_v4`, `upgrade_v3_to_v4`, `actor_entity_parameters()`. | `~350` |
| **Python Parser** | `src/civ_ai/civ5/training/dataset.py` & `coev_episode_parser.py` | Interleaved `ENT1`+`TRA2` reader, `ParsedMajorTraj` optional entity fields, `COEV1BIN` `schema_version=2` ragged pack/unpack & `expand_entities_into()`. | `~200` |
| **Python Learner** | `src/civ_ai/civ5/training/coev_learner_server.py` | Add `--arch v4`, `--warm-start-v3`, unique-snapshot scatter in `_assemble_major_tensors`, pass entity tensors + `step_to_local_snap` to `forward` & `unroll_plan_memory`, entity LR param group. | `~160` |
| **Gate-0 Tests** | `tests/test_v4_world_entities.py` | Full automated parity, warm-start, cache, codec, gradient, and latency verification suite. | `~350` |

### 5.2 Mandatory Gate-0 Verification Suite (`tests/test_v4_world_entities.py`)

Must pass **100%** before any cloud training run:

1. **Zero-Warning C++14 Compile:** `clang++ -std=c++14 -O2 -Wall -Wextra -Werror` on both SSE4.1 (macOS/Windows lockstep) and AVX2+FMA3 (Linux training) builds.
2. **Real `M12`/`M13` `0.0 ULP` Backward-Compat & Warm-Start:**
   - Load real `CVN3` weights into C++ v4 `Policy` and Python `upgrade_v3_to_v4(...)`.
   - Assert exact bit-identity (`0` ULP `memcmp`, `max|diff| == 0.0`) on logits, `PlanMemoryGRU` unrolls, and critic values across all 7 hooks and random entity sets `L ∈ [0, 33]`.
3. **Full Non-Zero `CVN4` C++ ↔ Python Parity (`max|diff| < 1e-5`):**
   - Randomize all `1,186,688` weights (`gamma_attn = 0.20`, `gamma_ce = 0.25`, non-zero `W_ent_trunk`, `W_me_g`, `W_me_c`).
   - Assert `max|logit_cpp - logit_py| < 1e-5` and `max|m_cpp - m_py| < 1e-5` across all 7 hooks, `K ∈ {1, 2, 7, 16}`, `L ∈ {0, 1, 20, 33}`, and 5-turn `PlanMemoryGRU` sequences (both SSE4.1 and AVX2).
4. **C++ Cache Invariance (`0.0 ULP`):** Stress-test `EntityCacheEntry` + `StateCacheEntry` across 48 states, 18 `z` vectors, `m_w` vs `m_oppW`, and mid-turn invalidations against uncached reference (`0` ULP mismatch).
5. **Codec Round-Trip Bit-Identity:** Write mixed `ENT1`+`TRA2` from C++ → `pack_episode_coev1` (`schema_version=2`) → `unpack_episode_coev1` → assert `np.array_equal == True` on all ragged entity arrays & `step_to_snap`, plus clean backward-compat load of `schema_version=1` payloads.
6. **Zero-Saddle Gradient Flow:** Verify step-1 `grad != 0` on `W_ent_trunk`, `W_me_{g,c}`, `gamma_ce` from warm-start, and step-2 `grad != 0` (finite, non-NaN) on 100% of `WorldEntityEncoderV4` parameters.
7. **Strict FoW Audit & Microbenchmark:** Verify unmet/fogged/invisible entities are masked/zeroed per Section 2 tables, and confirm C++ `EncodeWorldEntities + ScoreCandidates` stays `< 100 µs` worst-case (`L=33, K=16`) and `< 25 µs` amortized.

### 5.3 Implementation Effort Estimate

- **C++ header + SIMD kernels + `ExtractWorldEntities` + 7-hook patch:** `90–110 min`
- **Python `WorldEntityEncoderV4` + `CVN4` codec + `upgrade_v3_to_v4`:** `45–60 min`
- **`ENT1` / `COEV2BIN` parser + `coev_learner_server.py` wiring:** `45–60 min`
- **Gate-0 parity test suite + C++ DLL build & latency check:** `45–60 min`
- **Total:** **`~225–270 min` (`3.75–4.5 hr`) serial**, or **`~120–150 min` wall-clock** split across 2 parallel workers (C++ DLL + Python model/learner).
