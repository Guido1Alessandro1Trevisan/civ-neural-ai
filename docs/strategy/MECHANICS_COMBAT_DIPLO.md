# Vox Populi Combat, Diplomacy & Asymmetric Civ Mechanics Analysis (0-Buff Emperor / Immortal / Deity)

*Read-only audit of `v2/mac-build/work/Community-Patch-DLL-v2/CvGameCoreDLL_Expansion2/` + Vox Populi meta research, cross-checked with the Agent Council (`ask_both`).*

---

## 1. Vox Populi Combat Math & Tactical Execution

### Exact Combat & Positioning Math in C++
- **Net Adjacency Flanking (`CvPlot::GetEffectiveFlankingBonus`, `CvPlot.cpp:3869`)**:
  - Unlike vanilla, every land/naval combat unit contributes to flanking, but VP computes **net** adjacency:
    $$\text{FlankBonus} = (\text{FlankAttackModifier} + 10) \times \max(0,\; N_{\text{adjFriendliesToTarget}} - N_{\text{adjEnemiesToAttacker}})$$
  - Shock I–III (+5% each) and Overrun (+25%) scale this multiplier sharply. Surrounding a target with mobile/blocker units *before* committing melee attacks multiplies Combat Strength (CS) by +20% to +80%+.
  - Ranged flanking (`CvPlot::GetEffectiveFlankingBonusAtRange`, `CvPlot.cpp:3886`, unlocked by Skirmisher's *Envelopment*) cannot be counter-flanked: $(10 + \text{FlankMod}) \times N_{\text{adjFriendliesToTarget}}$.
- **City Blockade Bonus (`CvUnit::GetMaxAttackStrength`, `CvUnit.cpp:16655`)**:
  - A fully blockaded city (`IsBlockadedWaterAndLand()`) grants **`+20%` attack strength** (`BLOCKADED_CITY_ATTACK_MODIFIER`) to all attackers — surrounding a city with Zone of Control (ZoC) before assaulting cuts required siege turns drastically.
- **Ranged-Before-Melee & Wounded Modifiers (`CvUnit.cpp:16616, 16772–16781`)**:
  - `GetDamageCombatModifier()` reduces a damaged unit's effective CS. Firing Air/Siege/Ranged *first* drops defender CS before melee trades HP, AND activates `attackWoundedModifier()` / `attackBelow50HealthModifier()` (Charge, Infiltrators, Barrage/Targeting lines).
  - Siege splash damage (`GetSplashDamage()`, `CvUnit.cpp:32756`) and multi-attack bonuses (`GetNumTimesAttackedThisTurn`, `CvUnit.cpp:16665, 16795`) further reward concentrated focus-fire on 1–2 targets per turn rather than spreading chip damage.
- **Wounded Unit Rotation & Pillage-to-Heal**:
  - In `TacticalAIHelpers::FindBestUnitAssignments` (`CvTacticalAI.cpp:12272`), `gMinHpForTactsim = 50 - 2 * iOffenseFlavor` (`:12348`, applied as a position-score penalty at `:8178`). High-offense leaders commit 30-HP veterans into fatal trades instead of rotating them out via `PlotHealMoves` (`CvTacticalAI.cpp:1469`).
  - Pillage-to-heal (+25 HP base) is already modeled in `CvUnit::shouldPillage` (`CvUnit.cpp:10465`) and `ScorePlotForPillageMove` (`CvTacticalAI.cpp:7898`), and executed post-attack (`CvTacticalAI.cpp:3743`), so the bigger tactical gap is **target-class priority** (killing enemy Siege/Ranged/Air over fortified Melee) and **veteran HP preservation**.
- **Naval/Amphibious & Late-Game Air/Carrier/AA**:
  - Unpromoted amphibious attacks suffer `-50%` (`AMPHIB_ATTACK_MODIFIER`, `CvUnit.cpp:16724`); river crossings `-20%` (`:16717`).
  - Air combat runs before ground sim in `CvTacticalAI::ExecuteAttackWithUnits` (`CvTacticalAI.cpp:3412–3413`: `ExecuteAirSweep` → `ExecuteAirAttack`), with air target selection in `FindAirTargetNearTarget` (`CvTacticalAI.cpp:3164`, hooked by `TH2_AIR_CARRIER_ASSIGN` in `tactical-micro/hooks_tactical_micro.diff`). Sweeping enemy interceptors before committing bombers prevents catastrophic AA attrition.
- **City Ranged Strikes**: Handled via `CvCity::getBestRangedStrikeTarget` (`CvCity.cpp:33171`) and `PlotSurgicalCityStrikeMoves` (`CvTacticalAI.cpp:1962`); aligning city fire with field focus-fire finishes wounded siege/ranged threats for free.

---

## 2. Unit Promotion Selection (`CvUnit::AI_promote` / `AI_promotionValue`)

- **Why VP Promotions Are Massive on Immortal/Deity**:
  - On 0-buff Deity, a Level 4–5 veteran is worth 2.5–3.5 fresh units in effective combat power and supply efficiency:
    - **Logistics** (`GetExtraAttacks() = +1`, even with `-30%` RCS): ~1.4x–1.7x net DPS + double XP generation + move-after-shoot flexibility.
    - **Range** (`GetRangeChange() = +1`, `-20%` RCS): 3-range Crossbows/Frigates/Artillery fire outside city/counter-ranged retaliation, eliminating attrition.
    - **March** (`GetFlatHealRate()`, heals every turn regardless of action) + **Cover I/II** (`+25% / +50%` `GetRangedDefenseMod()`): turns melee/mounted blockers into unkillable ZoC walls against Deity archer/crossbow carpets.
    - **Siege / Indirect Fire / Air Repair / Sortie**: breaks fortified Deity capitals and sustains bomber/fighter tempo.
- **Critical Flaws in VP's Baseline AI (`CvUnit.cpp:32010–33050`)**:
  1. **0–100% Uniform RNG Noise (`CvUnit.cpp:32095`)**: `iValue += GC.getGame().randRangeExclusive(0, iValue, ...)` literally doubles-or-zeroes promotion scores at random, frequently throwing away optimal paths.
  2. **Myopic 1-Ply Lookahead (`CvUnit.cpp:32044–32071`)**: Only adds `iBestNextValue / 2` across direct OR-prereqs without checking full tree eligibility or planning 3–4-step builds (e.g., *Accuracy/Barrage I→II→III → Logistics/Range*, *Drill/Shock I→II→III → March/Blitz*).
  3. **Blind to Unit Role & Strategic Context**: `AI_promotionValue` (`CvUnit.cpp:32137`) weights stats mostly by leader personality flavors (`FLAVOR_OFFENSE`, `FLAVOR_DEFENSE`, etc.) rather than army role (e.g., siege specialist vs. anti-ranged blocker vs. city-taker). *(Note: the `+1000` Insta-Heal branch at `:32172` is still in C++, though bundled VP XML disables Insta-Heal in normal selection and earned promotions heal ~10 HP.)*
- **Neural Hook ROI**: **Extremely cheap.** `CvUnit::AI_promote()` is a single decision site (called from `CvPlayerAI.cpp:224` and `CvMilitaryAI.cpp:611`), with only 2–8 legal `canPromote()` candidates per promotion. Reranking candidates **immediately before the RNG at `CvUnit.cpp:32095`** (and logging pre-RNG baseline scores) yields high Elo per FLOP.

---

## 3. Diplomacy, War Weariness, Vassalage & Coalitions

- **War Weariness Math (`CvPlayer.cpp:36983–37146`)**:
  - Starts ticking after 10 turns of war (`WAR_WEARINESS_MINIMUM_TURNS`, `:36983`) at 1% of current empire war value/turn plus unit/city/trade-route losses.
  - At 100% WW: **`-34%` Unit Supply** (`GetSupplyReductionFromWarWeariness`, `:37105`), **`+75%` Unit Production Cost** (`GetUnitCostIncreaseFromWarWeariness`, `:37110`), and **`34%` of Total Population as Unhappiness** (`GetUnhappinessFromWarWeariness`, `:37115`).
  - **Halves every turn at peace** (`:36978`). Winning sharp 10–20 turn wars and peacing out resets WW while keeping spoils.
- **War Score & Peace Treaty Extraction (`CvPlayer.cpp:37149`, `CvDealAI.cpp:5081`)**:
  - `GetWarScore(ePlayer)` = `range(WarDamageWeInflicted - WarDamageTheyInflicted, -100, 100)` where damage ratio is `(WarValueLost * 200) / CurrentEmpireValue` (`CvPlayer.cpp:36942`).
  - `CvDealAI::DoAddItemsToDealForPeaceTreaty` (`CvDealAI.cpp:5081`) uses an **adjusted** loser War Score (halved if becoming vassal, `-10` if no city in danger, `-25` if an endangered city is ceded) with sharp extraction cliffs:
    - `> 15`: Luxury resources (`:5157`)
    - `> 25` (and `cities > 1`): Endangered city (`:5129`)
    - `> 35`: Strategic resources (`:5156`)
    - `> 60`: Multiple non-endangered cities (`iWarScore / 5` % of total city value, `:5154`, if no single endangered city already added)
    - **Capitulation (Vassalage)**: Evaluated at `CvDiplomacyAI::IsCapitulationAcceptable` (`CvDiplomacyAI.cpp:56179`; voluntary vassalage at `DoMakeVassalageStatement`, `:29133`). Capitulating a broken Deity civ yields permanent gold tribute, automatic war ally, World Congress votes, and zero annexation unhappiness.
  - **Existing Hook Advantage**: `CvDiplomacyAI::DoUpdatePeaceTreatyOffers` (`CvDiplomacyAI.cpp:26562`) is **already wired** to `HOOK_WAR_DEC_PEACE` in `CivNeuralPolicyV2.h` — extending it with WW supply headroom, War Score cliff proximity, and capitulation/treaty-tier selection is the lowest-cost diplomacy upgrade.
- **Bribing 3rd-Party Wars & Anti-Runaway Coalitions**:
  - `CvDiplomacyAI::DoThirdPartyWarTrade` (`CvDiplomacyAI.cpp:30756`) calls `CvDealAI::IsMakeOfferForThirdPartyWar` (`CvDealAI.cpp:5797`).
  - Baseline hard-gates this behind a **40-turn cooldown** (`:30788`), blocks asking any civ with a DoF or Defensive Pact (`:30774–30779`), and skips prospective hires weaker than us (`:30782–30786`). For friends (DoF), coop wars go through `DoTestCoopWarDesire` (`CvDiplomacyAI.cpp:42168`).
  - Defensive Pacts (`DoDefensivePactOffer`, `:29166`): in `diplomacy/hooks_diplo.diff`, `DH0_ALLY_PACT` is veto-only (cannot proactively form anti-runaway pacts).
  - On 0-buff Deity, paying a dangerous neighbor to DoW a rival—or forming a coalition against the #1 runaway—is a primary survival & comeback lever.
- **Luxury Deals & World Congress**:
  - **Important C++ correction**: `CvDiplomacyAI::DoLuxuryTrade` (`CvDiplomacyAI.cpp:31018`) / `CvDealAI::IsMakeOfferForLuxuryResource` (`CvDealAI.cpp:6079`) only triggers to **buy** a spare luxury when unhappy—it is *not* an outbound surplus-luxury-for-GPT selling lever (selling excess luxuries for GPT requires an outbound offer candidate).
  - **World Congress**: Real decision sites are `CvLeagueAI::AllocateVotes` (`CvVotingClasses.cpp:11729`) and `CvLeagueAI::AllocateProposals` (`:14038`) (`DoVotes` at `:10278` is just the outer loop). High-leverage Deity resolutions (*Scholars in Residence* for tech catch-up, *Sanction* runaway, *World Fair/Games*) fire infrequently (~once per 20–30 turns), making this a clean but lower-priority hook than combat/upgrades/peace.

---

## 4. Asymmetric Civ Synergies (48 VP Civs — Zero-Buff Immortal/Deity)

| Archetype | Top VP Civs | Core Zero-Buff Deity Advantage | Neural AI Conditioning Needed |
| :--- | :--- | :--- | :--- |
| **Science & Specialist Scaling** | **Babylon, Korea** | Early Great Scientists / specialist yield scaling out-paces Deity tech lead, unlocking Machinery/Navigation/Dynamite/Flight timing spikes first. | Prioritize specialist buildings, Academies, defensive chokepoint hold until tech-spike upgrade window. |
| **XP / Promotion Snowball Domination** | **Zulu, Aztec, Rome** | **Zulu** Ikanda (*Buffalo* promotions + flanking + low upkeep) turns melee into unkillable flankers; **Aztec** harvests Culture/Food/Golden Ages from continuous kills; **Rome** snowballs conquered infrastructure. | Aggressive Authority opening, high veteran-preservation threshold, chain-capitulation rather than over-annexation. |
| **Early Timing-Window Conquest** | **Huns, Assyria** | **Huns** crush an adjacent Deity neighbor before AI bonuses compound; **Assyria** steals Deity's starting tech lead directly via city capture. | Pre-build + mass-upgrade on UU tech, push War Score > 25/60 quickly before WW hits, then pivot to consolidation. |
| **Naval / Espionage / Trade Snowball** | **England, Arabia** | **England** dominates coastal/ocean maps (Longbow 3-range + Ship of the Line + Spy tech-steals); **Arabia** scales religious/trade-route yields off huge Deity AI cities to buy CS allies & upgrades. | Map-aware naval production (`H3`), protect cargo ships fiercely (plundered routes spike WW), leverage GPT for bribes & mass upgrades. |
| **Wonder / Tall / One-City Specialists** | **Egypt, Venice** | **Egypt** wins key Wonders + stable Burial Tomb economy; **Venice** (high-variance on Deity) relies on Merchant of Venice CS puppets, protected trade routes, and gold-buying armies. | Diplomatic shield (DoFs/bribes/DPs) mandatory; zero tolerance for lost trade routes or WC embargoes. |

---

## 5. Top 5 Highest-ROI Combat & Diplomacy Mechanics (Ranked)

*Ranked by **(a) expected Elo gain vs. Emperor/Immortal/Deity (0 buffs)** and **(b) C++ neural hook cheapness** in `Community-Patch-DLL-v2` (noting that `CivNeuralPolicyV2.h` currently exposes 7 macro/tempo hooks, while `tactical-micro/` and `diplomacy/` patches hold separate micro/diplo heads).*

| Rank | Mechanic | Elo Impact (0-Buff Deity) | C++ Hook Cheapness | Exact C++ Hook Site(s) in `Community-Patch-DLL-v2` |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Tactical Focus-Fire, Flanking & Veteran Rotation** | **Highest (Tier S+)** — Eliminates meatgrinder losses vs. Deity carpets; focuses enemy Siege/Ranged/Air, maximizes net flanking & +20% blockade, rotates wounded veterans. | **Low–Medium** (avoid hooking inner `FindBestUnitAssignments` loop; bias target table + precomputed class weights + heal threshold) | `CvTacticalAI::UpdateTargetScores` (`CvTacticalAI.cpp:2820`), `ScoreAttackDamage` (`:7329`), `CvTacticalAI::PlotHealMoves` (`:1469`) & `gMinHpForTactsim` (`:12348`/`:8178`), `FindAirTargetNearTarget` (`:3164`), `CvCity::getBestRangedStrikeTarget` (`CvCity.cpp:33171`) |
| **2** | **Unit Promotion Path Selection** | **Very High (Tier S)** — Removes 0–100% RNG noise & 1-ply myopia; builds Logistics, Range, March, Cover II veterans worth ~3x fresh units per supply slot. | **Very Cheap** — 1 function, 2–8 legal candidates, ~5–20 calls/turn; log/rerank immediately before RNG. | `CvUnit::AI_promote` (`CvUnit.cpp:32010`, hook right before RNG at `:32095`; baseline scorer `CvUnit::AI_promotionValue` at `:32137`) |
| **3** | **Mass-Upgrade Timing & Supply-Cap Disbanding** | **High (Tier A+)** — Enables human Machinery/Navigation/Dynamite/Flight gold-upgrade spikes, preserves high-XP UU upgrades, and prevents WW supply-cap paralysis. | **Very Cheap** — Small candidate list of upgradeable/obsolete units, called once per turn. | `CvHomelandAI::PlotUpgradeMoves` (`CvHomelandAI.cpp:1817`, before `SetAuxIntData`/sort), `CvMilitaryAI::FindUnitToScrap` (`CvMilitaryAI.cpp:2734`), `CvMilitaryAI::DisbandObsoleteUnits` (`:2573`) |
| **4** | **Peace Treaty Extraction, War Weariness & Capitulation Timing** | **High (Tier A+)** — Cuts wars before WW (-34% supply / +75% unit cost) cripples economy; cashes out at WarScore >25/>60 cliffs & forces Vassalage/Capitulation. | **Cheapest (Already Wired!)** — Extends existing `HOOK_WAR_DEC_PEACE` block with WW headroom, treaty tier, and capitulation. | `CvDiplomacyAI::DoUpdatePeaceTreatyOffers` (`CvDiplomacyAI.cpp:26562`), `CvDealAI::DoAddItemsToDealForPeaceTreaty` (`CvDealAI.cpp:5081`), `CvDiplomacyAI::IsCapitulationAcceptable` (`CvDiplomacyAI.cpp:56179`), `CvPlayer::GetWarScore` / `GetWarWearinessPercent` (`CvPlayer.cpp:37149`, `:37001`) |
| **5** | **Proactive 3rd-Party War Bribes & Anti-Runaway Coalitions** | **High (Tier A)** — Diverts Deity rushes onto neighbors and forms anti-runaway coalitions; highest survival lever when behind in military might. | **Medium** — Must add buyer-side threat/price scoring & relax baseline 40-turn cooldown/veto gates while preserving deal legality. | `CvDiplomacyAI::DoThirdPartyWarTrade` (`CvDiplomacyAI.cpp:30756`), `CvDealAI::IsMakeOfferForThirdPartyWar` (`CvDealAI.cpp:5797`), `CvDiplomacyAI::DoTestCoopWarDesire` (`:42168`), `CvDiplomacyAI::DoDefensivePactOffer` (`:29166`) |

*Honorable Mentions (lower frequency / secondary ROI):* **World Congress Voting & Proposals** (`CvLeagueAI::AllocateVotes` at `CvVotingClasses.cpp:11729`, `AllocateProposals` at `:14038` — great for *Scholars in Residence* & runaway sanctions), **Great General Citadel Placement** (`CvHomelandAI::ExecuteGeneralMoves` `:5156`, `CvPlayerAI::IsNicePlotForCitadel` `:3449`), and an outbound **Surplus-Luxury-for-GPT** selling offer (since `DoLuxuryTrade:31018` only buys luxuries when unhappy).
