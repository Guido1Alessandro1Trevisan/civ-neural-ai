# Vox Populi Economy, Snowball & Victory Mechanics (0-Buff Emperor / Immortal / Deity)

> **Source of truth:** Verified against `v2/mac-build/work/Community-Patch-DLL-v2/CvGameCoreDLL_Expansion2/` and cross-checked by Agent Council (`ask_both`). All C++ hook sites and formulas below reflect **exact Vox Populi (VP)** code, not vanilla Civ 5.

---

## 1. Vox Populi Happiness & Unhappiness Needs

### Exact VP Mechanics
* **Local Needs Formula** (`CvCity.cpp:21165–21360`): Every non-puppet, non-resistance, non-razing city computes four local Needs against global per-capita yield medians:
  $$\text{Need} = \text{clamp}\!\Big(\big\lceil \text{Pop} - \tfrac{\text{TotalCityYield}}{\text{ModifiedGlobalMedian}} \big\rceil - \text{LocalFlatReduction} - \text{GlobalFlatReduction},\; 0,\; \text{Pop}\Big)$$
  * **Distress:** Food (pre-consumption) + Production vs. `GetBasicNeedsMedian()`.
  * **Poverty:** Gold vs. `GetGoldMedian()`.
  * **Illiteracy:** Science vs. `GetScienceMedian()`.
  * **Boredom:** Culture vs. `GetCultureMedian()`.
  * **Religious Unrest** (`GetUnhappinessFromReligiousUnrest()`): Minority followers in the city.
  * **Urbanization & Empire Size:** Specialists generate Urbanization unhappiness; every **non-puppet** city increases empire-size Needs modifiers across the entire empire (`CvCity.cpp:20394`).
* **Critical VP Trade-Route Nuance:** Direct trade-route yields count toward reducing a city's local Poverty, Illiteracy, Boredom, and Production-Distress **without** inflating the global median (`CvGame.cpp:10561`; note food-half Distress helper `CvCity.cpp:23220` includes trade food).
* **How Top Deity Players Stay Happy While Snowballing:**
  1. **Dynamic Avoid-Growth (`SetForcedAvoidGrowth`):** Before a city grows into net-negative unhappiness (checked via `bForceRecalc = true`, which evaluates `Pop + 1`), lock growth until local infrastructure catches up.
  2. **Bottleneck-Targeted Infrastructure:** Never build generic buildings blindly; evaluate the marginal Needs reduction of each candidate building using VP's built-in `iAssumedExtraYieldRate` parameter on `GetDistress/Poverty/Illiteracy/Boredom`.
  3. **Paced Settling + Unique Luxuries:** Only found new non-puppet cities when empire happiness buffer can absorb the empire-size Needs jump across all existing cities.
  4. **Targeted Trade Routes:** Route Internal Food/Prod to Distress cities, External Gold to Poverty cities, External CS/Major to Illiteracy/Boredom cities.

### C++ Neural AI Hook Sites
* **Growth lock:** `CvCityCitizens::DoTurn()` (`CvCityCitizens.cpp:352`) → `CvCityCitizens::SetForcedAvoidGrowth(bool bAvoidGrowth, bool bReallocate)` (`:605`) & `DoReallocateCitizens()` (`:2130`).
* **Needs-targeted building valuation:** `CvBuildingProductionAI::CheckBuildingBuildSanity()` (`CvBuildingProductionAI.cpp:649`) & `CvCityStrategyAI::ChooseProduction()` (`CvCityStrategyAI.cpp:700`).
* **Exact Need queries (with `bForceRecalc` & `iAssumedExtraYieldRate`):** `CvCity::GetDistress()`, `GetPoverty()`, `GetIlliteracy()`, `GetBoredom()`, `GetUnhappinessFromReligiousUnrest()`.

---

## 2. Gold Economy, Mass-Upgrades & Building Investments

### Exact VP Mechanics
* **Building Investment System (No Vanilla Instant-Buy):** In VP (`CvCity.cpp:11661`, `12213`), spending gold on a building/wonder **invests** rather than instant-buys:
  * Reduces **remaining required Production** by **50%** for standard buildings (**25%** for World Wonders), plus trait/policy bonuses, always leaving at least 1 production (`1 turn`) to finish.
  * Gold cost defaults to 50% of the production-derived purchase price.
  * **High-ROI use:** Invest immediately in foundational/Needs buildings in new or conquered cities and key Science/Production multipliers (Universities, Workshops, Factories) the turn they unlock.
* **Mass-Upgrade Timing Spikes (Top Military-Economic Lever):**
  * Pre-building cheap units (Archers, Galleasses, Cannons) and **mass-upgrading** veterans on the exact turn a key military tech completes is far cheaper in hammers/gold and preserves promotions.
  * **Key VP Power Spikes:**
    * Composite Bowman → **Crossbowman** (Machinery)
    * Galleass → **Frigate** (Navigation)
    * Cannon → **Field Gun** → **Artillery** (VP inserts Field Gun in the siege chain)
  * **Treasury Reserve Discipline:** Naive AI spends spare gold on low-value plots/buildings right before a military tech finishes. Reserving gold 5–10 turns ahead of a key upgrade tech lets a 0-buff AI crush higher-difficulty armies before they adapt.

### C++ Neural AI Hook Sites
* **Gold allocation & investment:** `CvEconomicAI::DoHurry()` (`CvEconomicAI.cpp:3051`), `CvEconomicAI::StartSaveForPurchase()`, `CvEconomicAI::CanWithdrawMoneyForPurchase()` (`:1188`).
* **Mass-upgrade planning & execution:** `CvHomelandAI::PlotUpgradeMoves()` (`CvHomelandAI.cpp:1817`), `CvUnit::upgradePrice()`, `CvUnit::DoUpgradeTo()` (`CvUnit.cpp:14360`, shared execution point beneath `DoUpgrade(bool bFree)`).

---

## 3. Trade Routes (Internal Food/Prod vs. External Science/Gold)

### Exact VP Mechanics
* **Sea Domain Modifier:** In VP, Cargo Ships receive a **+25%** domain bonus where applied (`CvTradeClasses.cpp:1126`) — *not* vanilla's +100% — and International Science/Culture skip the domain modifier.
* **External Science Catch-Up Formula** (`CvTradeClasses.cpp:2764–2795`):
  $$\text{BaseSci} \propto \max\!\Big(1,\; \big\lfloor \sqrt{\text{TechDiff}} \cdot \tfrac{200}{125} \big\rfloor\Big) \times \text{OriginEra} + \text{PolicyBump}$$
  plus Cultural Influence bonuses (`GetInfluenceTradeRouteGoldBonus` / science influence) and **no distance penalty** (`iDistanceModifier = 0` for Science/Culture).
* **Existing VP AI Bug / Cheap Win:** `CvTradeAI::ScoreInternationalTR()` (`CvTradeClasses.cpp:6718`) approximates catch-up Science using a **linear** tech gap instead of calling `CvPlayerTrade::GetTradeConnectionValueTimes100()` (`:3604`). Simply feeding exact yields into a neural scorer immediately improves route selection.
* **Internal vs. External Heuristic by Phase:**
  * **Ancient–Classical:** External routes to Deity tech leaders for massive early Science catch-up + Gold to avoid bankruptcy; Internal Food/Prod only if GPT is safe and Capital/new cities need growth or Distress relief.
  * **Medieval–Renaissance:** Hybrid — External Gold routes to fund unit upgrade spikes and fix Poverty; Internal Food/Prod to snowball core Science/Production hubs.
  * **Industrial+:** Victory-driven — Internal Food/Prod for Science/Spaceship core; External CS/Major routes (with Statecraft/Corporations) for Diplomacy/Domination gold & influence.

### C++ Neural AI Hook Sites
* **Route type & target selection:** `CvTradeAI::GetPrioritizedTradeRoutes()` (`CvTradeClasses.cpp:5987`), `CvTradeAI::ScoreInternationalTR()` (`:6538`), `CvTradeAI::ScoreInternalTR()` (`:7372`), `ScoreFoodTR()` (`:7598`), `ScoreProductionTR()` (`:7588`).
* **Exact yield evaluator:** `CvPlayerTrade::GetTradeConnectionValueTimes100()` (`:3604`).

---

## 4. Conquest Economy: Puppet vs. Annex vs. Raze

### Exact VP Rules (`MOD_BALANCE_PUPPET_CHANGES`)
* **Puppets:**
  * **Yield Penalty:** `-70%` multiplicative (`PUPPET_YIELD_AND_SUPPLY_MODIFIER_MULTIPLICATIVE = 30`, `CvCity.cpp:23041`) on Gold, Science, Culture, Faith, Tourism, and Golden Age Points (traits/Imperialism can raise this; direct trade yields added afterward).
  * **Maintenance:** You still pay **100% of building maintenance** — poor puppets are gold sinkholes.
  * **Happiness & Scaling Advantage:** Puppets skip all 4 Needs (`CvCity.cpp:21167`), generate only `floor(Pop / 4)` + specialist unhappiness (`CvCity.cpp:20063`, `CvPlayer.cpp:22530`), and add **0%** to Tech cost (`CvTechClasses.cpp:1739`), **0%** to Policy cost (`CvPolicyClasses.cpp:4753`), and **0** to Empire-Size Needs scaling!
* **Immediate Annexation Bonus (Crucial VP Mechanic):**
  * Annexing **immediately on capture** (`CvCity.cpp:19559–19587`) grants a **free Courthouse investment** AND cuts remaining resistance turns by `floor(turns / 2)`.
  * Puppeting first and annexing later **forfeits** the free Courthouse investment.
* **Snowball vs. Bankruptcy Decision Rule:**
  1. **Immediate Annex:** Enemy capitals, wonder cities, high-pop/high-tile hubs when happiness buffer + gold can finish the Courthouse right after resistance.
  2. **Raze:** Low-value, poorly placed AI cities with no wonders/monopoly luxuries (prevents maintenance drain and empire bloat).
  3. **Puppet (Temporary or Permanent):** Only when happiness is near/below 0 during active war (temporary holding), or mediocre strategic/luxury-holding cities when you have Puppet bonuses (Venice/Imperialism) or want 0 tech/policy cost bloat.

### C++ Neural AI Hook Sites
* **Capture decision:** `CvPlayerAI::AI_conquerCity()` (`CvPlayerAI.cpp:300`) → `CvCity::DoAnnex(bool bRaze)`, `CvCity::DoCreatePuppet()`, `pCity->doTask(TASK_RAZE)`.
* **Post-capture follow-up:** `CvPlayerAI::AI_considerAnnex()` (`CvPlayerAI.cpp:689`) & `CvPlayerAI::AI_considerRaze()` (`:842`).

---

## 5. Great People Timing & Religion Beliefs

### Exact VP Mechanics
* **Great Scientist (Academy vs. Bulb — Major VP Difference from Vanilla!):**
  * **Bulb value is fixed at unit BIRTH, not expenditure** (`CvUnit.cpp:1070`, `CvPlayer.cpp:50048`):
    $$\text{Bulb} = 3 \times \text{AvgScience}_{\text{last 10 turns}} \text{ (+ instant yield avg)} \times (1 + 0.10 \times \text{NumOwnedAcademies}) \times \text{Mods}$$
  * **Optimal Play:**
    1. **Plant Academies early** (Ancient–early Renaissance): every Academy permanently increases **all future GS bulbs by +10%** in addition to tile Science.
    2. **Never hoard an already-born GS expecting its bulb to grow** — only hold briefly to snipe a specific timing tech. Instead, **time GS birth / Faith-purchase** 10+ turns after a sustained Science spike (e.g., Public Schools / Research Labs).
* **Great Engineer:** Almost always save for contested high-ROI World Wonders (Porcelain Tower, Hubble, Ideological Wonders) or critical immediate infrastructure; Manufactory only if no contested wonder is within reach.
* **Great General (Citadel):** High-leverage defensive/offensive land-grab — steals adjacent tiles to secure strategic resources (Iron/Coal/Oil), lock choke points, and trigger Authority yields.
* **Religion Beliefs:** On 0-buff Deity, founding a religion is contested; if secured, prioritize **Needs-fixing & scaling beliefs** — Follower buildings with dual yields/Needs relief (Pagodas, Mosques, Mandirs), Founder beliefs that scale with wide/tall empire (e.g., Ceremonial Burial for GP Faith/Culture, Revelation/Tithe-slot yields), and Enhancer/Reformation beliefs matching victory path (e.g., Crusader Spirit for domination, passive trade-route spread for science/diplo).

### C++ Neural AI Hook Sites
* **Great People decision (cheapest hook — 1 call per unit):** `CvPlayerAI::ProcessGreatPeople()` (`CvPlayerAI.cpp:1389`) → `GetDirectiveScientist()`, `GetDirectiveEngineer()`, `GetDirectiveGeneral()`.
* **Execution & Citadel targeting:** `CvHomelandAI::ExecuteScientistMoves()` (`:4591`), `ExecuteEngineerMoves()` (`:4633`), `ExecuteGeneralMoves()` (`:5156`), `CvPlayer::FindBestCultureBombPlot()`.
* **Religion beliefs:** `CvReligionAI::ScoreBelief()` (`CvReligionClasses.cpp:7807`) shared by `ChoosePantheonBelief()`, `ChooseFounderBelief()`, `ChooseFollowerBelief()`, `ChooseEnhancerBelief()`, `ChooseReformationBelief()`.

---

## 6. Top 5 Highest-ROI Economy & Snowball Mechanics (Ranked)

Ranked by **(a) Elo impact vs. Emperor/Immortal/Deity (0 buffs)** and **(b) engineering cost to hook into our C++ neural AI**:

| Rank | Mechanic | Elo Impact (0-Buff E/I/D) | Hook Cost | Exact C++ Hook Sites (`CvGameCoreDLL_Expansion2`) | Why This Rank |
|---:|---|---|---|---|---|
| **1** | **Happiness/Needs Control & Growth/Expansion Pacing** | **Very High** (every game, all victories) | **Low–Med** | `CvCityCitizens::DoTurn()` (`SetForcedAvoidGrowth`), `CvBuildingProductionAI::CheckBuildingBuildSanity()`, `CvCity::GetDistress/Poverty/Illiteracy/Boredom()` | An unhappiness spiral kills every run regardless of victory type. Hooking growth locks + Needs-aware building scoring using VP's `bForceRecalc` / `iAssumedExtraYieldRate` prevents collapse and unlocks safe wide/tall scaling. |
| **2** | **Gold Stockpiling, Mass-Upgrade Spikes & 50% Investments** | **Very High** (decisive war & infra tempo) | **Low–Med** | `CvEconomicAI::DoHurry()`, `StartSaveForPurchase()`, `CanWithdrawMoneyForPurchase()`, `CvHomelandAI::PlotUpgradeMoves()`, `CvUnit::DoUpgradeTo()` | Synchronizing treasury reserves with Crossbow/Frigate/Field Gun/Artillery timings plus 50% building investments in new/conquered cities is the #1 tempo multiplier to beat higher-difficulty AIs with 0 handicaps. |
| **3** | **Trade Route Optimization (Internal vs. External Sci/Gold)** | **High** (every game; fixes Needs + tech gap) | **Very Low** | `CvTradeAI::GetPrioritizedTradeRoutes()`, `ScoreInternationalTR()`, `ScoreInternalTR()`, `CvPlayerTrade::GetTradeConnectionValueTimes100()` | Cleanest single-point hook in the DLL. Immediately fixes VP's linear-science heuristic bug in `ScoreInternationalTR()` and balances catch-up Science, Poverty Gold, and Distress Food/Prod dynamically. |
| **4** | **Conquest Economy: Immediate Annex vs. Puppet vs. Raze** | **High** (domination & snowball pivot) | **Very Low** | `CvPlayerAI::AI_conquerCity()`, `AI_considerAnnex()`, `AI_considerRaze()`, `CvCity::DoAnnex()`, `DoCreatePuppet()` | Single decision point per conquered city. Exploiting VP's immediate-annex free Courthouse investment + half-resistance while razing junk and puppeting only under unhappiness/cost pressure turns war into exponential snowball instead of bankruptcy. |
| **5** | **Great People Timing (GS Birth-Bulb/Academy, GE, GG) & Religion** | **Med–High** (compounding late-game edge) | **Very Low** | `CvPlayerAI::ProcessGreatPeople()` (`GetDirectiveScientist/Engineer/General`), `FindBestCultureBombPlot()`, `CvReligionAI::ScoreBelief()` | Tiny hook surface (`GetDirective*` + `ScoreBelief`). Enforcing early Academies (+10% per Academy to all future GS bulbs), birth-timed GS bulbs, GE Wonder saves, and Needs-fixing beliefs compounds across the whole match. |
